# SGLang 侧补丁与适配器改动清单

`run_server.sh` 之外，SGLang 安装目录里还有多处必须的修改（§1–§7）。升级/重装 sglang 后会丢失，
需要重新应用。§8 是最新 checkpoint 适配及视觉权重加载 bug 修复记录（适配器侧 + 权重视图）。

## 1. `sglang/srt/dllm/config.py` — 注册 dLLM 架构

`DllmConfig.from_server_args` 的 `DLLM_PARAMS` 里加一项，否则启动时报
`Unknown diffusion LLM: DiffusionVLQwen3VLForConditionalGeneration`：

```python
"DiffusionVLQwen3VLForConditionalGeneration": {
    "block_size": getattr(model_config.hf_config, "bd3lm_block_size", 8),
    "mask_id": getattr(model_config.hf_config, "mask_token_id", 151671),
},
"DiffusionVLOpenPanguVLForConditionalGeneration": {
    "block_size": getattr(model_config.hf_config, "bd3lm_block_size", 4),
    "mask_id": getattr(model_config.hf_config, "mask_token_id", 46014),
},
```

注意两个旧 checkpoint 的 config.json 里都没有写 `bd3lm_block_size` / `mask_token_id`，
所以 getattr 的默认值（Qwen3-VL: 8/151671，OpenPangu: 4/46014）就是实际生效值。
最新训练权重 `combined224k_ep3` 的 config.json 显式写了 `bd3lm_block_size: 8`、
`mask_token_id: 46014`；但 YAML 的 `block_size` 会覆盖它（`dllm/config.py`），因此新
checkpoint 必须使用对应的 block=8 YAML（`op8_hybrid_canvas.yaml` /
`op8_low_confidence_parity.yaml`），不能套用旧的 block=4 `op_hybrid*.yaml`。

## 2. `sglang/srt/model_executor/forward_batch_info.py` — 跨 prompt 末尾的去噪块

`_compute_mrope_positions_extend` 里，MRoPE 位置只覆盖 prompt。dLLM 的一个去噪块
（`block_size` 个 token）可以跨过 prompt 末尾：模型侧 prompt 长度是
`文本 token + 图像 token`，通常不是 `block_size` 的整数倍，最后一个块就是
「若干 prompt token + 若干 mask」。此时 `mm_input.mrope_positions[:, prefix:prefix+ext]`
只切出不足 `extend_seq_len` 的列数，填 buffer 时报
`The size of tensor a (8) must match the size of tensor b (7)`。

修法：缺的位置按 `mrope_position_delta + 绝对下标` 顺序补齐（mask 位置是纯文本位置）；
切空的块直接按同一公式生成整段。

```python
elif mrope_positions.numel() == 0:
    delta = int(mm_input.mrope_position_delta.reshape(-1)[0].item())
    lo = extend_prefix_len
    hi = extend_prefix_len + extend_seq_len
    mrope_positions = (torch.arange(lo, hi, dtype=torch.int64) + delta)
    mrope_positions = mrope_positions.unsqueeze(0).repeat(3, 1)
if mrope_positions.shape[1] != extend_seq_len:
    got = mrope_positions.shape[1]
    delta = int(mm_input.mrope_position_delta.reshape(-1)[0].item())
    lo = extend_prefix_len + got
    hi = extend_prefix_len + extend_seq_len
    if hi > lo:
        tail = (
            torch.arange(lo, hi, dtype=torch.int64) + delta
        ).unsqueeze(0).repeat(3, 1)
        mrope_positions = torch.cat([mrope_positions, tail], dim=1)
    else:
        mrope_positions = mrope_positions[:, :extend_seq_len]
```

## 3. 启动参数里必须显式 `--dtype bfloat16`（不是补丁，但同样必须）

两个 checkpoint 的 config.json 都没有 `torch_dtype` 字段，SGLang 的 `dtype: auto`
会因此回退到 **fp16**，而 DiffusionVL 训练/HF 参考都在 **bf16**。实测 fp16 与 bf16
在 OpenPangu 上输出完全不同（45892×16 vs 78058×16）——该模型分布非常平，dtype
不同会直接改变 argmax。两个启动脚本都已写死 `--dtype bfloat16`。

## 4. 大图必须调大 `SGLANG_VLM_CACHE_SIZE_MB`（环境变量，非补丁）

SGLang 的逐图像素 embedding 缓存（`MultiModalStaticCache`）默认只有 **100 MB**，
而 Qwen3-VL 一张 16k token 的图 embedding 为 16235×4096×2 B ≈ **133 MB**，永远放不进去。
dLLM 的 prefill 按块（8 token）推进，每块都会查一次该缓存——缓存全 miss 时**每块重跑一次
vision tower**，16256 token 的请求冷启动 ~50.8 分钟。设为 4096 MB 后同一请求降到
**72 s**（vision tower 只跑一次）。两个启动脚本都已默认
`export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-4096}`。

## 5. `sglang/srt/dllm/algorithm/low_confidence.py` —— 提交策略扩展（threshold / quota / hybrid）

原实现是全局阈值提交（threshold=1.0 时每步恰好 1 个位置）。对分布很平的 checkpoint
（本例两个 AR2Diffusion checkpoint），0.9 阈值也常只提交 1 个位置，OpenPangu（block=4）
几乎无并行收益。补丁给 `LowConfidence` 增加三种模式：

- `threshold`（默认，行为与原来完全一致）：置信度过阈值的位置全部提交，无位置过阈值时
  提交 top-1。
- `quota`：LLaDA 式配额调度 `quota_schedule(m0, steps, t)`——起始有 `m0` 个 mask 的块
  分配 `steps` 步，前 `m0 % steps` 步每步提交 `m0 // steps + 1` 个位置，其余步提交
  `m0 // steps` 个（按置信度 top-k，只排 masked 位置，`argsort(stable=True)` 与
  `argmax` 的并列语义一致）。`commit_k: N` 可覆盖调度为固定每步 N 个。
  **`steps == block_size` 时每步恰好 1 个位置，轨迹与 `threshold: 1.0` 逐 token 一致**。
- `hybrid`：阈值提交 ∪ 配额下限。有余力时（高置信）按阈值一次提交更多，分布平坦时由
  配额保底。两个 checkpoint 的最终配置：`hybrid_qwen.yaml`（block 8, 0.9, steps 3）、
  `op_hybrid.yaml`（block 4, 0.9, steps 2）。

实测（hello.png 256 token）：OpenPangu 6.678 s → **4.586 s**（对 AR ×0.59 → ×0.87）；
Qwen3-VL 2.038 s → **1.984 s**。单测：`CUDA_VISIBLE_DEVICES="" <venv>/bin/python
sglang_adapter/test_commit_policy.py`（12 项，CPU）。

注意两点：

- quota/hybrid 带每请求状态（`_QuotaState`，经 dLLM FDFO 的 `algo_states` 传递）；在把
  dLLM 循环重新纳入 CUDA graph 捕获前，这份状态计算需要设备化（当前仍禁用 graph）。
- 本环境的 token 级对比只能在同一进程内做：同一配置两次启动、同一请求的 logits 就不同
  （跨块置信度 0.092/0.154 vs 0.371/0.198），进程内重复请求则可复现。等价的判据是单测
  ＋服务端逐步 `[COMMIT]` 日志（`DVLM_DEBUG_COMMIT=1` 打开），不是跨进程 token 相同。

## 适配器侧（本目录，不需要改 SGLang）

- `diffusionvl_qwen3_vl.py`：模型类、权重名重映射、全层 `AttentionType.ENCODER_ONLY`、
  `LogitsProcessor(return_full_logits=True)`。
- `diffusionvl_processor.py`：注册 MM 处理器；把单个 `<|image_pad|>` 展开成
  `t*h*w/merge²` 个；**关掉 artifact 快路径**（`uses_media_artifacts_without_cache = False`），
  否则处理器返回的 input_ids 里图像段是 hash 占位 id，而不是 image token。
  （2026-12-18 已重写为 HF-parity 的 `<image>` → `-200` 原地展开 + HF MRoPE 布局，
  见 §9.1。）
- `run_server.sh`：`--mm-preprocess-cache-size-mb 0` 配合上一条，让请求走
  `process_mm_data`，图像 token 才会被正确展开。

## 6. 块对角 canvas 预填（P1，`prefill_canvas_tokens`）

BD3 的 prompt 原本按 `block_size` 逐块前向：16k 图像 token 的冷启动要 ~2032 次
8-token `DLLM_EXTEND`（约 72 s，几乎全是小 GEMM 的调度/带宽开销）。canvas 预填把
「若干个完整块」合成一次 `DLLM_EXTEND` 前向，用块对角掩码（块内双向、块间因果）
保持与逐块前向相同的可见性；跨 prompt 末尾的残块和整个生成阶段仍走原 `block_size`
路径。开关是算法 YAML 里的 `prefill_canvas_tokens`（0=关闭；启用时取 ≥block_size，
按块对齐使用）。实测见 REPORT.md §2.4。

改动清单（重装 sglang 后需要按序重放）：

- `sglang/srt/dllm/config.py`：`DllmConfig` 增加 `prefill_canvas_tokens`（校验 0 或
  ≥`block_size`），`from_server_args` 从 `algorithm_config` 读取。
- `sglang/srt/dllm/prefill_canvas.py`（新文件）：`canvas_extend_len`（按块截断到
  prompt 末尾）、`block_causal_mask`（int8 稠密掩码，行主序 `[extend, prefix+extend]`，
  `allowed = kv<prefix or (kv-prefix)//B <= q//B`）、`build_canvas_masks`（按请求拼接，
  返回元素偏移 `mask_indptr`）。CPU 单测：`sglang_adapter/test_prefill_canvas.py`。
- `sglang/srt/managers/schedule_policy.py`：新增 `_dllm_canvas_limit`；
  `_init_dllm_meta` 把 `rem_dllm_tokens` 预算放大到 `max_running_reqs*max(block, canvas)`；
  `_get_dllm_remain_tokens`/`_by_demand` 对 canvas 预填不再压到 block；
  `_get_dllm_extend_len` 与 `add_dllm_staging_req` 把 chunk 截到
  `committed_len - prefix_len`（不越过 mask 尾巴）并向下对齐到 block_size。
- `sglang/srt/dllm/algorithm/low_confidence.py`：`_is_canvas_batch`
  （`input_ids.numel() > batch_size*block_size`）、`_attach_canvas_mask`
  （在 `model_runner.device` 上建掩码并挂到 ForwardBatch）、`run()` 的 canvas 分支
  （一次 forward、不 step、不产 token、states 原样返回）。`DVLM_DEBUG_CANVAS=1`
  打印 `[CANVAS-ATTACH]`。
- `sglang/srt/model_executor/forward_batch_info.py`：`DLLM_EXTEND` 的 positions 改为按
  `batch.extend_lens` 逐请求生成（每请求全部等于 block_size 时与原行为逐位一致）；
  `dllm_prompt_mask` 在块宽不等时退化为逐 token 形式；新增字段
  `dllm_prefill_canvas` / `dllm_canvas_mask` / `dllm_canvas_mask_indptr`
  （`dataclasses.replace` 会携带它们穿过 eager input registry）。
- `sglang/srt/layers/attention/triton_backend.py`：eager extend 元数据构造时读取
  `forward_batch.dllm_canvas_mask`/`_indptr` 填 `ForwardMetadata.custom_mask/mask_indptr`
  （普通 extend 仍为 None）。`DVLM_DEBUG_CANVAS=1` 打印 `[CANVAS-META]`。
- `sglang/srt/dllm/mixin/scheduler.py`：`process_batch_result_dllm` 对
  `max(batch.extend_lens) > block_size` 的批次早退——只报 prefill 统计并
  `stream_output`，跳过 FDFO 的逐块 token 写回（其断言要求 `len(next_token_ids)==block_size`）。

约束：

- canvas 只在 eager 路径实现；两个 launcher 已带
  `--disable-decode-cuda-graph --disable-prefill-cuda-graph`。若要重新开启 CUDA graph，
  `_update_dllm_buffers`（`qo_indptr` 定步长、`max_extend_len=block_size`）与图内
  掩码缓冲需要另行处理。
- 掩码内存 = `extend × (prefix+extend)` 字节/请求（C=2048、P=16k 时约 34 MB，
  每轮重建）；内核按 `custom_mask != 0` 读取 int8，行宽必须等于 `prefix+extend`
  （`skip_prefix_custom_mask=True` 时 prefix 段不读掩码）。
- 与 Kern 语义无关的已知环境限制仍适用（见 §5 末尾）：跨进程 token 级对比无效。

YAML：`hybrid_qwen_canvas.yaml`（2048）、`op_hybrid_canvas.yaml`（1024）——两者已是
`run_server.sh` / `run_server_openpangu.sh` 的默认配置（可用 `DIFFUSIONVL_DLLM_CONFIG`
覆盖）；`hybrid_qwen.yaml`/`op_hybrid.yaml` 不带该键（默认 0），用于 A/B 基线。

## 7. confirm-fuse（P2，`confirm_fuse: true`）与 OpenPangu MRoPE 修正

### 7.1 问题：每块多一次「确认前向」

BD3-LM 的 FDFO 循环里，`done` 是在 commit **之前**算的（`block_mask_index.sum(dim=1)==0`），
所以一个块被提交填满后，下一轮还会以「整块已提交、无 mask」的状态再跑一次
`block_size` 前向（confirm 轮）：它不改变任何 token，只负责把这最后一个块的最终 KV 写进
cache 并把 token 交给上层。原实现每块的前向数：

- OpenPangu（block=4，hybrid steps=2）：2 轮 quota commit + 1 轮 confirm = **3 前向/块**，
  256 token 共 64 块 ≈ 194 次前向；
- Qwen3-VL（block=8，threshold 0.9 经常整块提交）：1 轮 commit + 1 轮 confirm = **2 前向/块**。

### 7.2 方案：把 confirm 轮与下一块的第一步合并

confirm 轮的输入是「已提交的块」（已知 token、无 mask），下一块第一步的输入是
`[该已提交块 | 新 mask 块]`。两者用块对角（这里只有 2×2 块）自定义掩码一次前向即可：
extend 长度 `2*block_size`，`[confirm 块]` 对前缀因果、块内双向；`[下一 mask 块]` 能看到
前缀和 confirm 块，看不到另一行内的其他 query。内核走已有 canvas 的 `custom_mask` 通路
（`build_canvas_masks` / `block_causal_mask`），结果：

| 模型 | 原来 前向/块 | confirm-fuse 后 |
|---|---|---|
| OpenPangu（block=4，hybrid steps=2） | 3 | **2**（256t：~194 → ~131 次） |
| Qwen3-VL（block=8，threshold 奇偶整块提交） | 2 | **1**（整块提交时） |

token 轨迹与原来等价：confirm 块只要「最终 KV + 已决定 token」，下一块的去噪状态从
`_fresh_block_state` 重新初始化（quota 的 `m0=block_size` 或 threshold 的 None）。
非整块提交的普通轮、残块、prompt canvas 轮不受影响（YAML 关闭 `confirm_fuse` 即回到原路径）。

### 7.3 改动清单（重装 sglang 后需要按序重放）

- `sglang/srt/dllm/config.py`：`DllmConfig` 增加 `confirm_fuse: bool = False`，
  `from_server_args` 从 `algorithm_config` 读取。
- `sglang/srt/dllm/mixin/req.py`：
  - `dllm_window_pending_masks()` / `dllm_confirm_pending()` 判定「当前是否处于可融合的
    confirm 轮」（非 separate 模式、`dllm_incomplete_ids` 恰好一整块、KV 已持有该块、
    `prefix_len == dllm_block_offset`、fill 末尾恰好多出一整块且无待去噪 mask）；
  - 新增 `dllm_confirm_fuse` 请求标志（`init_diffusion_llm`/`reset_dllm_progress` 置 False）；
  - **顺带修复 latent bug**：`_init_fill_ids_for_dllm` 非 separate 分支里
    `dllm_block_offset` 原来每次只 `+ block_size`，而 canvas 预填一次前进整块 canvas 长度，
    导致冷请求（cache miss 走 canvas）的 `block_offset` 与实际 `prefix_len` 漂移
    （例如 off=4 vs prefix=272），既阻塞 confirm-fuse 也让 `forward_batch.positions` 对冷
    canvas 请求取错（MRoPE 位置由 `prefix_lens` 另算，之前被掩盖）。改为初始化后直接
    `self.dllm_block_offset = self.prefix_len`（上一轮 checkpoint 的 extend 末尾）。
- `sglang/srt/managers/schedule_policy.py`：新增 `PrefillAdder._can_fuse_dllm_confirm`
  （要求 `confirm_fuse` 开启、非 separate、非 canvas、非按需预算、候选 extend 长度恰为
  `block_size`、页对齐、剩余 token 预算 ≥ `2*block_size`、next-token 预算 ≥
  `2*block_size + page_size`、请求处于 confirm-pending）；`add_dllm_staging_req` 命中时
  在 `full_untruncated_fill_ids` 末尾追加一整块 `mask_id`、`extend_end = prefix_len + 2B`、
  只按新块 `block_size` 记入预算（服务器日志 `#new-token` 会显示 4 而 extend_len=8）。
  `DVLM_DEBUG_FUSE=1` 打印 `[FUSE-CHECK] ok=... reason=...`。
- `sglang/srt/mem_cache/allocation.py`：`_alloc_extend_loc_with_kv_reuse` 支持
  `extend_len == retained_len + fuse_block`（保留块复用前缀 KV 槽位，新块单独分配
  `fuse_slots`，页对齐要求 `block_size % page_size == 0`）。
- `sglang/srt/model_executor/forward_batch_info.py`：`ForwardBatch` 新增
  `dllm_confirm_fuse_flags`（`init_new` 透传）。
- `sglang/srt/dllm/algorithm/low_confidence.py`：
  - `_attach_canvas_mask(..., prefill_canvas=...)` 区分 canvas 预填轮与 confirm-fuse 轮
    （两者共用 `block_causal_mask` / `dllm_canvas_mask` 通道，但 fuse 轮要 step 产 token）；
  - `step` 拆出 `_step_blocks(input_ids_2d, logits_2d, block_mask_index_2d, states)` 供
    子块视图复用；新增 `_fresh_block_state`；
  - `run()` 优先检查 `forward_batch.dllm_confirm_fuse_flags`，有任一真则走
    `_run_confirm_fused`：挂块对角掩码（`prefill_canvas=False`）、一次 forward，对融合请求
    把输出按 `[confirm | next]` 切两半，confirm 半原样作为本轮 token，next 半用
    `_step_blocks` 做一次去噪并以新状态返回；accept 固定 `block_size`；混合 batch 中的普通
    请求宽度仍为 `block_size`，按原逻辑返回。
- `sglang/srt/dllm/mixin/scheduler.py`：
  - `_create_dllm_batch` 把每个 req 的 `dllm_confirm_fuse` 写入
    `new_batch.dllm_confirm_fuse_flags`；
  - `process_batch_result_dllm` 的 canvas 早退条件加上「无 confirm-fuse 标志」；
  - FDFO 结果分支支持 `len(next_token_ids) == 2 * block_size`：切分 confirm/pending，
    按原逻辑裁剪/发射 confirm tokens，`update_finish_state` / 结束判断；未结束时把 pending
    写回 `dllm_incomplete_ids` 与 `algo_states`，调用 `checkpoint_kv_cache(req, tree_cache)`
    发布 confirm 块的最终 KV（并令 `prefix_len = extend_end = accepted_end`），再置
    `dllm_block_offset = accepted_end`。
- `sglang_adapter/openpangu_vl.py`（适配器侧）——**MRoPE 修正**：原来的
  `OpenPanguMRotaryEmbedding` 只覆盖了 `get_cos_sin_with_position`（Qwen3/llama 快路径才会
  调用，Qwen2Attention 不用），CUDA 实际走继承来的 `forward_cuda -> forward_triton`，
  用的是「连续分段 [10,27,27] + GPT-J 相邻配对」，与 HF openPangu 的
  「rarest-first 交错车道 + `rotate_half` 半切分」不一致（CPU 数学对拍最大差 ~4.9）。
  现改为覆盖 `forward_triton`（调用 `triton_mrope_fused` 的 `is_interleaved_glm` 分支，
  传入 `self.lane_axes`，`is_neox_style=True`）、`forward_native`/`forward_cpu`（按
  `lane_axes` 逐车道选轴并 `apply_rotary_emb(..., neox=True)`），构造时强制
  `is_neox_style=True`。CPU/GPU 单测 `sglang_adapter/test_openpangu_mrope.py`：
  `forward_native` 与 HF 公式最大差 0（逐位），CUDA `forward_cuda` 与 HF 公式最大差
  2.4e-7（float32 舍入）。

测试：`CUDA_VISIBLE_DEVICES="" <venv>/bin/python sglang_adapter/test_confirm_fuse.py`
（7 项：单请求融合输出/掩码/状态、跨块续跑到结束、threshold 模式部分提交、混合 batch
偏移、prompt_mask 保护字面 mask token、req 判定、YAML 开关）与
`sglang_adapter/test_openpangu_mrope.py`（CPU 4 项 + CUDA 1 项，含新 config 兜底与
`<image>` 归一化测试）。实测见 REPORT.md §2.5 / §2.6。

YAML：`op_hybrid_canvas.yaml` 与 `hybrid_qwen_canvas.yaml` 已加 `confirm_fuse: true`
（两个 launcher 的默认配置）；`op_hybrid.yaml` / `hybrid_qwen.yaml` 保持不带该键，用于 A/B。
新权重（block=8）使用 `op8_hybrid_canvas.yaml`（threshold 0.9、steps 4、canvas 1024、
confirm_fuse）或 `op8_low_confidence_parity.yaml`（threshold 1.0、steps 8、canvas 1024、
confirm_fuse）。

## 8. 最新 checkpoint combined224k_ep3 适配、视觉权重加载与归一化修复

### 8.1 权重视图（不改原 checkpoint，仅新建 `-sgl` 目录）

原目录
`/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/train_out/openpanguvl_combined224k_ep3`
是训练框架保存的顶层合并权重（单 `model.safetensors`，17.56 GB，719 个 BF16 tensor，
键名/shape/dtype 与旧 `OpenPangu-VL-7B-AR2Diffusion-sgl` 逐键一致），config 由
transformers v5 写入。新建
`/public/users/xuemaixuan/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl`，软链
`model.safetensors` / `tokenizer.model` / `tokenization_openpangu.py` /
`tokenizer_config.json` / `chat_template.jinja` / `preprocessor_config.json`，并写一份
SGLang 可解析的 `config.json`：

- `model_type: "qwen2"`，`architectures: ["DiffusionVLOpenPanguVLForConditionalGeneration"]`
  （适配器/DllmConfig 注册名）；
- 删除 `auto_map`（否则 transformers v5 的 AutoConfig 会优先加载远端自定义类）；
- 顶层显式 `eos_token_id: 45892`、`bos_token_id: 1`、`pad_token_id: 2`、
  `bd3lm_block_size: 8`、`mask_token_id: 46014`、`min_pixels: 147456`、
  `max_pixels: 1048576`、`vocab_size: 153376`、`tie_word_embeddings: false`；
- `text_config` 复制原 config 文本部分并去掉 `rope_parameters`/`model_type`，补
  `"rope_scaling": {"rope_type": "default", "type": "default", "mrope_section": [10,27,27],
  "mrope_interleaved": true}`（保留 `rope_theta: 64000000.0`）；
- 顶层保留 `mm_vision_tower`（指向新 ckpt）、`mm_projector_type: "openpangu_merger"`、
  `mm_hidden_size: 3584`、`mm_vision_select_layer: -2`、
  `mm_vision_select_feature: "patch"`、`mm_patch_merge_type: "flat"`、
  `use_mm_proj: true`、`eager_vision_backbone: true`、`image_token_id: 46005`、
  `vision_start_token_id: 45986`、`vision_end_token_id: 46007`、`video_token_id: 144208`
  以及新 `vision_config`（`in_channels: 3`，旧为 `in_chans`）。

### 8.2 适配器修复（`sglang_adapter/`）

1. **`openpangu_vl.py` — `load_weights` 覆盖（重大 bug 修复）**：
   SGLang `Qwen2ForCausalLM.load_weights` 的 v1 路径会
   `if "rotary_emb.inv_freq" in name or "projector" in name: continue`，跳过整个
   `model.mm_projector.merger.fc1.{weight,bias}`；同时把 `up_proj` 按 stacked 规则映射为
   `gate_up_proj`，而 vision tower 是独立 `up_proj`（无 `gate_up_proj` 参数），导致 26 层
   vision block 的 `mlp.up_proj.{weight,bias}` 全部 not-found 未加载。新覆盖的
   `DiffusionVLOpenPanguVLForConditionalGeneration.load_weights` 先对
   `model.vision_tower.*` / `model.mm_projector.*` 按原名直接 `weight_loader`，其余交给
   `super().load_weights`。修复后服务日志 0 条 `not found in params_dict`，旧 checkpoint
   同样受益。
2. **`openpangu_vl.py` — `get_image_feature` 补齐模型侧图像归一化**：
   HF `OpenPanguVisionTransformer` 在视觉塔前做 `rescale(1/255)` + CLIP normalize
   （mean `[0.48145466, 0.4578275, 0.40821073]`，std `[0.26862954, 0.26130258, 0.27577711]`，
   float32 计算后转 bf16）。适配器原先直接把 processor 的原始像素送塔；现在在
   `pixel_values = pixel_values.to(device, dtype)` 之后、调用 `vision_tower` 之前按 HF 的
   `(n, c, p, p)` reshape 做同一归一化再 reshape 回 `(n, c*p*p)`。验证：同图与 HF
   processor 的 pixel_values max diff = 0，prompt 展开 id 逐个一致。
3. **`openpangu_vl.py` — `rope_parameters` 兜底**：`_raw_text_config` 的磁盘回填 key 增补
   `"rope_parameters"`；`_build_text_config` 取
   `raw_rope = tc.get("rope_scaling") or tc.get("rope_parameters")`，正常设置
   `cfg.rope_scaling` 与 `cfg._sgl_mrope_section`。否则新 config 在
   `OpenPanguDecoderLayer` 构造时抛 `rope_scaling` 缺失 ValueError。
4. **`openpangu_vision.py` — 视塔 RoPE float32**：`_rotary_full` 不再把 `torch.outer(seq,
   inv_freq)` cast 到 bf16，与 HF 参考一致。
5. **`openpangu_processor.py` — pixel 预算读 config 与 `<image>` 归一化**：
   `OpenPanguImagePreprocessor(min_pixels=getattr(hf_config, "min_pixels", 50176),
   max_pixels=getattr(hf_config, "max_pixels", 3312400))`；新权重用 config 的
   147456/1048576（framework.png prompt 4189→1314，benchmark.png 4148→1338），
   旧权重无键时保持旧默认。另外 `_tokenize` 把字面量 `<image>` 归一化为原生
   `[unused18][unused19][unused20]` 再分词，与 HF `DiffusionVLOpenPanguVLProcessor`
   的 `tokenizer_image_token` 等价（MedEvalKit / SGLang 评测客户端按 HF 口径传
   `<image>`；未归一化时 SGLang 会报 `images but 0 image tokens`）。
6. **新 YAML**：`op8_hybrid_canvas.yaml`、`op8_low_confidence_parity.yaml`（见 §7 末尾）。
7. **测试**：`test_openpangu_mrope.py` 新增 `test_rope_parameters_config_fallback`
   与 `test_image_marker_normalization`（CPU 共 4 项 + CUDA 1 项，全过）。
   服务日志无 params not-found；parity 配置下 hello 64t 与 HF 前 9 token 逐位
   一致，结果见 REPORT.md §2.6。

注意：该 bug 影响所有 OpenPangu 图像输出（旧权重也一样）。旧报告中的速度计时仍可用
（计算 shape 未变），但 token/文本质量与“与 HF 对齐”的旧结论均由 §2.6 的新权重结果替代；
旧权重若用于质量对比，应在修复后重跑。

### 8.3 MedEvalKit 四数据集全量评测脚本与结果（2026-12-18/19，本次新增）

- 新增 `sglang_adapter/run_openpangu_sglang_eval_full.sh`：PATH_VQA（8 chunks）+
  PMC_VQA（16 chunks）顺序评测，逐 chunk 落盘 `results_${i}.json`（存在即跳过，支持续跑），
  缺失 `results.json` 时用 `--reuse_existing_results True` 聚合，最后 `num_chunks=1`
  重新打分生成 `metrics.json`/`total_results.json`；需要 parity 服务
  `op8_low_confidence_parity.yaml`（GPU0:31001）。评测环境需导出
  `PYTHONPATH=<MedEvalKit_v2>/.agents/skills/dvlm-parallel-eval/vendor_py:<MedEvalKit_v2>`
  （`.venv` 缺 `pylatexenc` 等 vendored 包）。
- 评测服务使用 `--max-running-requests 32` + `SGLANG_EVAL_CONCURRENCY=32`
  （与 Qwen 分支一致），并保留 `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0`；
  全量 42694 题期间服务日志 0 条 `StateCheckError`/Traceback。
- `eval_parity_compare.py` 增加全量分块兼容：当 `num_chunks=1` 且目录内存在多个
  `results_[0-9]*.json` 时，按 `idx = c + j*file_chunks` 还原原始 dataset index
  （并验证索引连续无重复），再做逐题对齐；`num_chunks=1` 全量对比时断言结果条数
  与 HF baseline 相等。`--chunk-map` 仍用于子集对比。用合成 SLAKE 2-chunk 拆分验证
  还原一致，并重跑 SLAKE/VQA_RAD/PATH/PMC 全量通过。
- 全量结果（详见 REPORT.md §3.1）：
  SGLang 26077/42694 = 61.08%，HF ragged 26134/42694 = 61.21%，
  **Δ = -0.13 pp（McNemar p=0.3365）**；相对 HF batch1（26100/42694 = 61.13%）
  **Δ = -0.05 pp（p=0.7071）**。分数据集（vs ragged）：SLAKE 1674/2094 (-0.05pp,
  p=1.000)、VQA_RAD 248/451 (+1.77pp, p=0.169)、PATH_VQA 3693/6719 (-0.07pp,
  p=0.824)、PMC_VQA 20462/33430 (-0.18pp, p=0.286)。平均 response token 长度与
  HF 差 ≤0.61。
- 输出：SLAKE/VQA_RAD 在
  `/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_eval_parity_20261218/`
  （含 `compare_ragged_partial.json` 等）；PATH_VQA/PMC_VQA 及四数据集合并摘要
  `compare_ragged_all4_full.json`、`compare_batch1_all4_full.json` 在
  `.../sglang_eval_parity_20261218_full/`。strict 单请求 16 题 probe 输出在
  `..._probe16_max1/`，最终答案 16/16 一致、准确率 13/16 相同。
- 注意：`num_chunks>1` 生成的 `results.json` 为 chunk-major（`results_0..N-1` 顺序拼接），
  不能直接按原始 dataset 顺序与 HF 对比；`sglang_eval_parity_20261218_full/` 的
  PATH/PMC 对比已由 `eval_parity_compare.py` 自动合并；旧的
  `run_openpangu_sglang_eval.sh`（SLAKE/VQA_RAD 全量 + PATH/PMC 子集）保留作子集回归。
- 复现命令（服务需按 parity 配置启动，见 REPORT.md §4）：
  `SGLANG_EVAL_CONCURRENCY=32 bash sglang_adapter/run_openpangu_sglang_eval_full.sh <out_dir>`；
  对比示例：
  `PYTHONPATH=<MedEvalKit_v2>/.agents/skills/dvlm-parallel-eval/vendor_py:<MedEvalKit_v2> .venv/bin/python sglang_adapter/eval_parity_compare.py --hf-root <hf_root> --sglang-root <out> --datasets PMC_VQA --chunk-map PMC_VQA=1:0 --datasets-path /public/users/fuxiaojin/codes/medical_RL-main/data/raw`。
- 单测：`test_openpangu_mrope.py` 的 `test_image_marker_normalization` 覆盖 `<image>`
  归一化；CPU 4 项 + CUDA 1 项通过。

### 8.4 精度对齐的 threshold 加速配置与批量引擎优化（2026-12-19，本次新增）

目标：在保持四数据集全量准确率对齐 HF ragged 的前提下降低 OpenPangu 推理开销。
对 block=8 最新权重（combined224k ep3）扫描了提交策略（服务均 GPU0:31001
`--max-running-requests 32`，confirm_fuse + canvas 1024 不变）：

| 配置 | mode/threshold/steps | hello 256t 中位 | forwards/256t | SLAKE 全量 | VQA_RAD 全量 |
|---|---|---:|---:|---:|---:|
| `op8_hybrid_canvas.yaml` | hybrid / 0.9 / 4 | 1.739 s / 147.2 tok/s | 73 | 1619/2094 = 77.32%（−2.67pp, p=0.0002） | 231/451 = 51.22%（−2.00pp, p=0.356） |
| `op8_threshold_canvas.yaml`（推荐） | threshold / 0.9 / — | 2.573 s / 99.5 tok/s | 107 | 1660/2094 = 79.27%（−0.72pp, p=0.163） | 235/451 = 52.11%（−1.11pp, p=0.405） |
| threshold 0.8（候选） | threshold / 0.8 / — | 2.408 s / 106.3 tok/s | 102 | 1654/2094 = 78.99%（−1.00pp, p=0.092） | 241/451 = 53.44%（+0.22pp, p=1.0） |
| threshold 0.7（弃用） | threshold / 0.7 / — | 2.044 s / 125.3 tok/s | 85 | 1629/2094 = 77.79%（−2.20pp, p=0.0008） | 239/451 = 52.99%（−0.22pp, p=1.0） |

结论：hybrid 强制 quota 下限会在低置信位置提前提交 token，输出文本明显破坏
（SLAKE/VQA_RAD exact_response 0；SLAKE 掉 -2.67pp 显著），不能作为精度对齐配置。
threshold 模式只在高置信（>0.9）时多提交，其余回退 HF 同款 top-1；`threshold=0.7`
在 SLAKE 显著掉点，`threshold=0.8` 边界 p=0.092，`threshold=0.9` 最稳（SLAKE
−0.72pp p=0.163、VQA_RAD −1.11pp p=0.405）。新增 `sglang_adapter/op8_threshold_canvas.yaml`
作为精度优先的加速配置（仍保留 `op8_low_confidence_parity.yaml` 作为严格 HF 协议）。

**批量引擎优化（`low_confidence.py` `_run_confirm_fused_batched`）**：`batch_size>1`
的 confirm-fuse decode 轮原实现按请求逐个调用 `_step_blocks`（每轮 32 次小 softmax/
argmax kernel 与 64 次 `.tolist()` GPU sync）；新增按 fused / normal 两组分别 stack
后一次调用 `_step_blocks`，语义与逐请求路径一致。CPU 单测
`test_confirm_fuse.py` 新增 `test_confirm_fused_batched_multiple_requests`（8/8 通过）、
`test_commit_policy.py` 12/12、随机 60 组 batch 与旧实现逐项等价（tokens/accept/
quota state/canvas mask）。实测 `batch_size==1` 路径不变（hello 256t 2.61s），
max32 评测吞吐 VQA_RAD 从 161.4s 降到 148.9s（+8%），SLAKE 从 639.3s 降到 587.7s
（3.56 题/秒；Qwen3-VL 分支 SLAKE 3.96 题/秒、VQA_RAD 3.61 题/秒；OpenPangu 平均
输出 token 约 2 倍于 Qwen，token 吞吐约 560 tok/s）。优化后 threshold 0.9 的
SLAKE 1666/2094=79.56%（−0.43pp, p=0.426）、VQA_RAD 246/451=54.55%（+1.33pp,
p=0.307），两数据集合计相对 HF ragged −0.12pp。最终 threshold 0.9 + 批量优化配置的四数据集全量复评（输出在
`sglang_thr090_batched_eval_20261218/`）：SGLang 26138/42694 = 61.22% vs HF ragged
26134/42694 = 61.21%（+0.01pp, McNemar p=0.9602）；vs HF batch1（26100/42694 =
61.13%）+0.09pp（p=0.5384）。分数据集 vs ragged：SLAKE 1666/2094=79.56%（-0.43pp,
p=0.4262）、VQA_RAD 246/451=54.55%（+1.33pp, p=0.3075）、PATH_VQA 3691/6719=54.93%
（-0.10pp, p=0.7542）、PMC_VQA 20535/33430=61.43%（+0.04pp, p=0.8161）；平均
response token 与 HF 差 ≤1.76。吞吐（max32）：VQA_RAD 3.03 q/s（148.9s）、SLAKE
3.56 q/s（587.7s）、PATH_VQA 2.44 q/s（420 tok/s）、PMC_VQA 3.91 q/s（712 tok/s）。
当前 GPU0:31001 服务运行在该最终配置 `op8_threshold_canvas.yaml` 上。

## 9. Qwen3-VL 评测精度对齐修复与 MedEvalKit 评测（2026-12-18）

### 9.1 HF-parity 多模态 processor

`sglang_adapter/diffusionvl_processor.py` 重写为 HF 布局（旧版把单个 `<|image_pad|>`
展开成 `t*h*w/merge²`，但保留了 vision 边界 token 且 MRoPE 位置按 SGLang 默认逻辑计算，
与 DiffusionVL checkpoint 的 LLaVA 式布局不一致）：

- 接受字面量 `<image>` / 原生 vision triple，统一归一化为 `<image>`；
- 交给 checkpoint 自带 HF processor 得到 `IMAGE_TOKEN_INDEX = -200` 的 `input_ids`，
  再按 HF `prepare_inputs_labels_for_multimodal` 规则，把每个 `-200` 原地替换为
  `t*h*w/merge_size²` 个 image token（**不插入** `<|vision_start|>` / `<|vision_end|>`）；
- 用 HF `build_qwen3vl_mrope_position_ids` 公式生成 3D MRoPE positions 与
  `mrope_position_delta`，随 processor 输出返回给 SGLang；
- `DIFFUSIONVL_MIN_PIXELS` / `DIFFUSIONVL_MAX_PIXELS` 覆盖 eval 像素预算
  （评测用 147456 / 1048576）；`uses_media_artifacts_without_cache = False` 保持关闭
  artifact 快路径。

单测：`CUDA_VISIBLE_DEVICES="" <sglang-venv>/bin/python sglang_adapter/test_qwen3vl_processor_parity.py`
（CPU 全部通过）。SLAKE 第 0 题实测 SGLang prompt token 数 293 与 HF 一致，解码回答连贯。

### 9.2 并发 dLLM 调度修复（`sglang/srt/dllm/mixin/scheduler.py`）

`--max-running-requests 32` 并发出现在通用 dLLM 调度层（Qwen3-VL / OpenPangu 共用）的
两类问题：

1. **混合阶段 batch 形状崩溃**：fresh 请求在 `init_next_round_input(self.tree_cache)`
   命中 prefix cache 且剩余尾块 `< block_size` 时，会从 `STAGING_PREFILL` 翻转为
   `STAGING_DECODE`；原 `_process_batch_by_phase` 仍把它加入 prefill pass，导致
   `extend_lens` 出现 3/4，`LowConfidence.step` 的
   `full_logits.view(batch_size, 8, 151936)` 报错；同时 canvas prefill 的 checkpoint
   写入会超出 `committed_len`。
   修复：`process_dllm_incoming_reqs(self, adder, reqs, running_batch, *, want_prefill=True)`
   在 `init_next_round_input` 后跳过 `req.is_dllm_prefill() != want_prefill` 的请求；
   `_process_batch_by_phase` 传入 `want_prefill=(incoming_phase == DllmReqPhase.INCOMING_PREFILL)`。
   被跳过的请求留在队列中，由同一调度步的 decode pass 处理。

2. **prefill pass 空批导致 on_idle 误报 KV 池 leak / 调度卡死**：当所有 incoming
   prefill 请求都因上述翻转被跳过时，`adder.can_run_list` 为空；原
   `_process_dllm_batches` 直接返回，`get_new_batch_dllm` 返回 None，`event_loop_normal`
   调用 `on_idle`。`is_fully_idle` 不把 `ListKind.DLLM` 当作活动（假设 last_batch 覆盖），
   于是 `_check_idle_pools` 把仍在 `waiting_queue` 中、持有私有 KV 页的活动 DLLM 请求
   误报成 `StateCheckError: pool memory leak detected!`。
   修复：`_process_dllm_batches` 在 prefill pass 后若 `adder.can_run_list` 为空，立即
   fallthrough 到 decode pass 再返回 `ForwardMode.DLLM_EXTEND`，保证同一调度步推进已翻转
   请求，不再 on_idle 假泄漏，也不会挂起。

另清理了调试期间加过的临时打印/计数（`schedule_policy.py`、`common.py`、`paged.py`、
`invariant_checker.py`、`req.py`、`low_confidence.py`、`schedule_batch.py`），
`_can_fuse_dllm_confirm` 简化为等价逻辑；`py_compile` 全部通过。验证序列：
`bench64 conc32 → bench1 → bench8 conc4`，全程无 StateCheckError / Traceback，
`/health` 始终 200。随后正式评测 SLAKE 2094 + VQA_RAD 451 + PATH_VQA 6719 全程无错误。

### 9.3 Qwen3-VL MedEvalKit 评测（GPU2 + 五卡并行，parity canvas 配置）

服务与评测环境（开始时 GPU3/4/5/7 被 rocket 的 `EvidenceBlockDiffusion` 占用、GPU0/1 也有
其他进程，均未触碰；先用空着的 GPU2 完成 SLAKE / VQA_RAD / PATH_VQA 全量，期间
GPU3/5/6/7 空出并确认 0% 占用后，PMC_VQA 用 GPU2/3/5/6/7 五张卡并行评测；GPU4 的
rocket 28GB 任务未触碰）：

```bash
CUDA_VISIBLE_DEVICES=2 \
DIFFUSIONVL_DLLM_CONFIG=/public/users/xuemaixuan/codes/DiffusionVL/sglang_adapter/qwen3vl_eval_parity_canvas.yaml \
DIFFUSIONVL_MIN_PIXELS=147456 DIFFUSIONVL_MAX_PIXELS=1048576 \
bash /public/users/xuemaixuan/codes/DiffusionVL/sglang_adapter/run_server.sh \
  /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/prep/qwen3vl_latest/ckpt_view \
  31012 --max-running-requests 32
```

```bash
export PYTHONPATH=/public/users/xuemaixuan/codes/MedEvalKit_v2/.agents/skills/dvlm-parallel-eval/vendor_py:/public/users/xuemaixuan/codes/MedEvalKit_v2
export SGLANG_EVAL_PORTS=31012 SGLANG_EVAL_CONCURRENCY=32
/path/to/DiffusionVL/.venv/bin/python \
  /public/users/xuemaixuan/codes/MedEvalKit_v2/.agents/skills/dvlm-parallel-eval/scripts/sglang/run_eval_sglang.py \
  --eval_datasets SLAKE,VQA_RAD,PATH_VQA,PMC_VQA \
  --datasets_path /public/users/fuxiaojin/codes/medical_RL-main/data/raw \
  --output_path /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/prep/qwen3vl_latest/sglang_eval/parity/run \
  --model_name DiffusionVL_SGLang \
  --model_path /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/prep/qwen3vl_latest/ckpt_view \
  --seed 42 --reasoning True --use_vllm False --eval_batch_size 64 \
  --max_new_tokens 1024 --max_image_num 8 --temperature 0 --top_p 1.0 \
  --repetition_penalty 1 --diffusion_steps 8 --remasking_strategy low_confidence_static \
  --diffusion_min_pixels 147456 --diffusion_max_pixels 1048576 \
  --test_times 1 --use_llm_judge False --num_chunks 1 --chunk_idx 0 --reuse_existing_results False
```

- 配置 `qwen3vl_eval_parity_canvas.yaml`：block 8、`threshold=1.0`、canvas 2048、
  `confirm_fuse: true`，对应 HF `low_confidence_static` steps=8 的精度等价协议；
  `--max-running-requests 32` 必须显式传（默认 DllmConfig 为 1）。
- 输出：`.../prep/qwen3vl_latest/sglang_eval/parity/run/`；逐题对拍结果：
  `.../sglang_eval/parity/compare_ragged_all4.json`（另有 `compare_ragged_slake_vqarad.json`、
  `compare_hfbs1_slake.json`、`compare_hfbs1_vqarad.json`）；服务日志
  `.../sglang_eval/logs/server_31012_eval.log` 等 31012–31016，评测日志
  `.../sglang_eval/parity/eval.log` 与 `eval_pmc.log`。
- 五卡阶段：GPU3/5/6/7 另起同配置服务（端口 31013–31016），评测设置
  `SGLANG_EVAL_PORTS=31012,31013,31014,31015,31016`、`SGLANG_EVAL_CONCURRENCY=160`、
  `--eval_batch_size 160`。PMC_VQA 33430 题主循环 48:13（≈11.6 q/s，平均生成 104.2 token）；
  5 个服务全程 0 次 `StateCheckError` / Traceback，评测结束后均已停止释放 GPU。
- 关键结果（详见 `REPORT.md §3.2`）：四数据集全量共 42694 题，SGLang
  23184/42694 = 54.30% vs HF ragged 23151/42694 = 54.23%，**Δ +0.08 pp**
  （SLAKE +0.29、VQA_RAD -1.55、PATH_VQA +0.42、PMC_VQA +0.02 pp，
  McNemar p 0.219–0.933；vs HF bs1 的 SLAKE/VQA_RAD：+0.43 / -0.67 pp，
  p=0.573 / 0.771）。逐题同判定率 88.7–92.8%，平均 response token 差 ≤0.63。
  单卡吞吐：SLAKE 2094 题 8:49（3.96 q/s）、VQA_RAD 451 题 2:05（3.61 q/s）、
  PATH_VQA 6719 题 35:08（3.19 q/s），对应约 300–350 tok/s（GPU2、conc32）。
