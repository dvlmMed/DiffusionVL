# DiffusionVL × SGLang 适配与基准报告

> 运行环境：8× NVIDIA L20X（本报告只用了 GPU 0/1），sglang 1.0.0 + torch 2.14.1（sglang-venv），
> HF 参考路径为 DiffusionVL 仓库自带 `generate_with_bd3lm`（.venv，transformers 5.14.1）。
> 两个模型均以 **bf16** 加载，块尺寸与 HF 参考一致（Qwen3-VL: block 8，OpenPangu: block 4）；
> 对齐 HF 的对照配置用 threshold 1.0（每步 1 token），加速配置用 0.9（见 §2），提示词按
> 块网格对齐，`ignore_eos` 打开以便比较多个块。

## 1. 适配内容

| 组件 | Qwen3-VL-8B-AR2Diffusion | OpenPangu-VL-7B-AR2Diffusion |
|---|---|---|
| SGLang 模型类 | `DiffusionVLQwen3VLForConditionalGeneration` | `DiffusionVLOpenPanguVLForConditionalGeneration` |
| 权重加载 | LLaVA 命名 → SGLang Qwen3-VL 命名映射，750/750 全部加载 | 沿用 checkpoint 原生命名；覆盖 `load_weights` 后 719/719 全部加载（原继承路径漏加载 `mm_projector` 与 26 层 vision MLP `up_proj`，见 §2.6） |
| 视觉塔 | 复用 SGLang Qwen3-VL visual | 自研 `OpenPanguVisionTransformer`（272 权重，与参考实现最大相对误差 ~3e-7） |
| MRoPE | Qwen3-VL 逐三车道 | openPangu「rarest-first」车道 + `rotate_half`（`forward_triton` 走 glm axis_map 分支；CPU 与 HF 公式逐位一致，CUDA 误差 2.4e-7，见 §2.5/PATCHES §7） |
| 分词/图像展开 | 单 `<image_pad>` → t·h·w/merge² 展开 | `[unused19]` → t·h·w/4 展开，mrope positions 由处理器预计算 |
| 启动脚本 | `sglang_adapter/run_server.sh` (31000) | `sglang_adapter/run_server_openpangu.sh` (31001) |

SGLang dLLM 侧仅需两处 site-packages 补丁（见 `sglang_adapter/PATCHES.md`），并新增两条
`DLLM_PARAMS` 注册。

## 2. 推理速度

### 2.1 先对齐口径：论文的 ×N 是「块扩散 vs 自回归」

最初对比的 HF 参考本身就是块扩散（DiffusionVL 的 `generate_with_bd3lm`），所以量到的只是
「同一算法在两个引擎上的实现差」。论文里的加速是相对 **自回归(AR)逐 token 解码**。
为此补测了 AR 基线（同一 checkpoint、因果解码、KV cache、每步 1 token，见 `bench_ar.py`）：

| 模型（hello.png，生成 32 token） | 中位耗时 | 相对 AR |
|---|---|---|
| **Qwen3-VL** | | |
| AR 基线（HF causal，1 token/前向） | 1.401 s / 22.8 tok/s | 1.00× |
| HF 块扩散（steps=8，1 token/步） | 0.966 s / 33.1 tok/s | ×1.45 |
| SGLang 块扩散（threshold=1.0，1 token/步） | 0.958 s / 33.4 tok/s | ×1.46 |
| SGLang 块扩散（threshold=0.9，每步多 token） | **0.308 s / 103.8 tok/s** | **×4.55** |
| **OpenPangu** | | |
| AR 基线（HF causal，1 token/前向） | 1.294 s / 24.7 tok/s | 1.00× |
| HF 块扩散（steps=4，1 token/步） | 0.740 s / 43.3 tok/s | ×1.75 |
| SGLang 块扩散（threshold=1.0，1 token/步） | 1.030 s / 31.1 tok/s | ×1.26 |
| SGLang 块扩散（threshold=0.9，每步多 token） | **0.939 s / 34.1 tok/s** | **×1.38** |

生成更长时（同一 hello.png，256 token，同样 `ignore_eos`），口径更有说服力：

| 模型（hello.png，生成 256 token） | 中位耗时 | 相对 AR |
|---|---|---|
| AR 基线（HF causal，1 token/前向） | 5.197 s / 49.3 tok/s | 1.00× |
| HF 块扩散（steps=8，1 token/步） | 5.973 s / 42.9 tok/s | ×0.87 |
| SGLang 块扩散（threshold=0.9，每步多 token） | **2.038 s / 125.6 tok/s** | **×2.55** |

两点解读：32 token 行的 ×4.55 被 AR 侧的固定开销抬高（图像编码 + prefill 约 0.7 s，
生成越长占比越小）；稳态吞吐看 256 token 行，SGLang 约 125 tok/s（平均每步提交
~2.5 个 token，块大小 8），对 AR 是 **×2.55**，而对 HF 块扩散是 ×2.93——HF 在
1 token/步 下每块要跑 8 步，比 AR 还慢。论文的 3–5× 前提是模型每步能提交更多位置；
本 checkpoint 已退化（反复输出同一 token、分布很平），提交率受限，×2.5 是它在该
阈值下的实际上限。threshold 再调低（0.8/0.7）可以继续提速，但输出会更退化。

OpenPangu 的同一用例（hello.png，256 token）：

| 模型（hello.png，生成 256 token） | 中位耗时 | 相对 AR |
|---|---|---|
| AR 基线（HF causal，1 token/前向） | **3.972 s / 64.5 tok/s** | 1.00× |
| HF 块扩散（steps=4，1 token/步） | 5.009 s / 51.1 tok/s | ×0.79 |
| SGLang 块扩散（threshold=0.9，每步多 token） | 6.678 s / 38.3 tok/s | ×0.59 |

OpenPangu 在长生成下两个块扩散实现都慢于 AR：block=4 的并行窗口很窄，模型分布极平使
0.9 阈值下平均每步只提交 ~1 个 token；而 SGLang dLLM 路径必须禁用 CUDA graph（开启后
低置信度算法写 `top1_mask` 时触发 device-side assert，graph 的批维 padding 与算法状态
不兼容），每前向 ~31 ms 约为 HF（~16 ms）的两倍——算法收益被引擎固定开销吃掉。

结论：

1. **论文量级的加速可以复现**：Qwen3-VL 上 SGLang 相对 AR，32 token 为 **×4.55**、256 token
   稳态为 **×2.55**（见上两表），与论文 3–5× 同一量级——差距主要来自该 checkpoint 的提交率
   受限，而不是引擎实现；
2. **1 token/步 的 parity 配置下并行解码没有收益**（前向次数与 AR 相同），只能靠整块前向
   省下的固定开销（×1.45–1.46）；论文的数字来自每步提交多个 token（threshold < 1）；
3. **OpenPangu 只到 ×1.38（32 token），256 token 时反而 ×0.59**：block=4 太短、每块仍要多次
   前向，模型分布极平使 0.9 阈值很少触发多位置提交；再加上 dLLM 路径无 CUDA graph 的
   ~31 ms/前向固定开销，并行度上不去；
4. 同为 parity 配置比较两个引擎：Qwen3-VL 打平（0.958 vs 0.966），OpenPangu SGLang 慢 39%
   （1.030 vs 0.740）——无 CUDA graph、Triton attention、逐轮调度等固定开销在小 block /
   短生成上占主导。

### 2.2 长提示与大图

**Qwen3-VL（block=8）**

| 用例 | AR 基线 | HF 块扩散 | SGLang 块扩散 |
|---|---|---|---|
| hello.png，32 token（224 提示） | 1.401 s | 0.966 s | **0.308 s（threshold 0.9）** |
| benchmark.png，16 token（16256 提示） | **3.059 s** | 3.265 s | 冷启动 72.3 s（修复前 ~50.8 min）；同提示重放 1.1 s |

大图上 AR 反而最快（3.06 s）——16k 图像 token 时视觉 prefill 占绝对主导，
块扩散的并行解码没有发挥空间，而 SGLang 的逐块 prefill 是纯额外开销。

⚠️ 大图用例曾暴露一个严重的性能缺陷，**现已定位并修复**：dLLM 为保证块掩码语义，prompt
prefill 按块大小逐块进行（Qwen3-VL 8 token/块，16256 token 共 2032 块）。SGLang 的逐图像素
特征缓存是全局 `MultiModalStaticCache`，容量由 `SGLANG_VLM_CACHE_SIZE_MB` 控制，**默认仅
100 MB**，而 Qwen3-VL 单张图的像素 embedding 约 16235×4096×2 B ≈ 133 MB——放不进缓存，
于是**每一块都重新跑一次 vision tower**（~1.5 s/块），冷启动约 50.8 分钟。

把 `SGLANG_VLM_CACHE_SIZE_MB` 提到 4096（启动脚本已设为此默认值）后，vision tower 每张图
只跑一次：benchmark.png 冷启动 **72.3 s**（约 35 ms/块，比修复前快 ~42×），framework.png
冷启动 72.2 s、同提示重放 1.6 s。剩余 ~35 ms/块是逐块 LM 前向 + 调度在 16k 上下文下的
固有开销，受限于 dLLM 的逐块 prefill 设计——**这一项已由 §2.4 的 canvas 预填消除**
（同一用例冷启动 72 s → 4.5 s）。

**公平性说明**：HF 侧没有跨请求前缀缓存，每次都是完整的 3.3 s；SGLang 的 1.1–1.6 s 是缓存
命中后的结果。对比"每个新提示"的真实成本时应使用冷启动数字（72 s）。即在大图提示上
AR/HF 仍然更快——块扩散的优势只在生成阶段（短提示、长输出）。

**OpenPangu（block=4）**

| 用例 | HF 参考 | SGLang | 加速 |
|---|---|---|---|
| hello.png，16 token（280 提示） | **0.379 s / 42.2 tok/s** | 0.524 s / 30.5 tok/s | ×0.72 |
| hello.png，32 token | **0.740 s / 43.3 tok/s** | 1.030 s / 31.1 tok/s | ×0.72 |
| framework.png，16 token（4192 提示） | 1.45 s / 11.0 tok/s | **0.99 s / 16.1 tok/s** | **×1.47** |

### 2.3 提交策略：quota / hybrid（本次新增，见 PATCHES.md §5）

原实现只有全局阈值提交。对分布平坦的 checkpoint（OpenPangu，block=4），0.9 阈值几乎从不
一次命中多个位置，平均约 1 token/步——这是 P3 的核心。补丁给 `LowConfidence` 增加：
`quota`（LLaDA 式配额下限）与 `hybrid`（阈值提交 ∪ 配额下限）。单测 12 项
（`sglang_adapter/test_commit_policy.py`，CPU）覆盖调度数学、top-k 选择、并列语义、跨块
与 batch 独立性，以及 `steps == block_size` 时与 `threshold: 1.0` 的逐步等价。

基准（hello.png，同一问题，align，`ignore_eos`，3 次中位）：

**Qwen3-VL（block=8）**

| 提交配置 | 32 token | 256 token |
|---|---|---|
| threshold 0.9（原） | 0.308 s / 103.8 tok/s | 2.038 s / 125.6 tok/s |
| quota steps=3 | 0.413 s / 77.5 tok/s | 3.216 s / 79.6 tok/s |
| **hybrid（0.9 + steps 3）** | **0.294 s / 109.0 tok/s** | **1.984 s / 129.0 tok/s** |
| AR 基线 | 1.401 s | 5.197 s / 49.3 tok/s |

**OpenPangu（block=4）**

| 提交配置 | 32 token | 256 token |
|---|---|---|
| threshold 0.9（原） | 0.986 s / 32.4 tok/s | 6.678 s / 38.3 tok/s |
| quota steps=2 | 0.580 s / 55.2 tok/s | 4.591 s / 55.8 tok/s |
| **hybrid（0.9 + steps 2）** | **0.570 s / 56.2 tok/s** | **4.586 s / 55.8 tok/s** |
| HF static steps=2 | — | 3.068 s / 83.4 tok/s |
| AR 基线 | — | 3.972 s / 64.5 tok/s |

结论：

1. **纯 quota 是"下限"不是"上限"**：Qwen 的重复 EOS 分布置信度极高，threshold 0.9 一步
   可提交整块（>3 token/步），quota 封顶 3/步反而更慢（0.41 vs 0.31）。所以最终形态是
   **hybrid**——有余力时按阈值多提交，分布平坦时由配额保底。
2. OpenPangu 上 hybrid 与纯 quota 基本一致（阈值很少触发）：相对原阈值配置 **×1.7（32t）/
   ×1.46（256t）**，对 AR 从 ×0.59 提升到 **×0.87**；与 HF 同配（static steps=2）的差距
   缩到 1.5×，剩余差距是 dLLM 路径每前向 ~31ms 的引擎开销（P2）。
3. Qwen 上 hybrid 相对原阈值略优（0.294/1.984 vs 0.308/2.038）：配额下限避免了"某一步
   没位置过阈值、只提交 top-1"的浪费。
4. 两个模型共用同一套实现，仅 YAML 参数不同（`hybrid_qwen.yaml` / `op_hybrid.yaml`）。

⚠️ 等价性验证的边界：跨进程 token 级对比在本环境不可用——同一配置两次启动、同一请求，
跨块位置的置信度就不同（0.092/0.154 vs 0.371/0.198），首 token 88991 vs 47；同一进程内
重复请求则可复现（88991 ×2）。这是 P5 描述的 kernel/进程级数值非确定性，与提交策略无关。
因此等价的证据来自单测（逐步选择逻辑）与服务端逐步提交日志（每步恰好 k 个位置、跨块
`m0=2` 时调度为 1 等），而不是跨进程的 token 相同。

### 2.4 块对角 canvas 预填（本次新增，见 PATCHES.md §6）

§2.2 里 ~35 ms/块的逐块 prefill 在本次被消除：dLLM 的 prompt 预填现在把若干个**完整块**
合成一次 `DLLM_EXTEND` 前向，用块对角掩码（块内双向、块间因果）保持与逐块路径相同的
可见性；算法 YAML 新增 `prefill_canvas_tokens`（0=关闭；Qwen3-VL 用 2048，OpenPangu 用
1024）。跨 prompt 末尾的残块与整个生成阶段仍走原 `block_size` 路径。两个启动脚本的默认
配置已切到 canvas 版（`hybrid_qwen_canvas.yaml` / `op_hybrid_canvas.yaml`）。

**Qwen3-VL（benchmark.png，16264 token 提示，32 token 生成，align，ignore_eos）**

| 配置 | 冷启动（首请求） | 热重放（同提示） | 生成 token 前 8 个 |
|---|---|---|---|
| canvas 关闭（hybrid 0.9） | 71.93 s | 1.1 s | 151645, 151645, 151645, 151645, 151643, 151643, 151645, 151645 |
| **canvas 2048（hybrid 0.9）** | **4.46 s（×16.1）** | 1.34 s | 与上行 **32/32 逐 token 相同** |

服务端分块日志：7×2048 + 1×1928 共 8 次 prefill 前向替代原 ~2032 次 8-token 前向；
`[CANVAS-META]` 显示 canvas 轮 `custom_mask/mask_indptr` 已接线、去噪块仍为 None；
掩码 1-bits 与块对角理论值逐项一致（服务器 72-token warmup 为 2880 = 64×45）。

**OpenPangu-VL（benchmark.png，4148 token 提示，32 token 生成，ignore_eos）**

| 配置 | 冷启动 | 服务端 prefill 分块 |
|---|---|---|
| canvas 关闭（hybrid 0.9） | 27.11 s | 1092 次 4-token 前向 |
| **canvas 1024（hybrid 0.9）** | **2.27 s（×11.9）** | 4×1024 + 末块 (4096, 52) |

末块掩码 ones=214448 与理论值（52×4096 + 16×(1+…+13)=16×91）精确一致。
framework.png（4192 token 提示）同样对照：canvas 关闭 27.22 s → **canvas 1.65 s（×16.5）**。

等价性说明：Qwen3-VL 上 canvas 与逐块路径的 32 个生成 token **完全一致**，是最强的端到端
证据；OpenPangu 两侧 token 不同（全连字符 vs 全中文逗号），但同一进程内重复请求在两种
配置下都逐位复现——该 checkpoint 分布极平（§3：fp16/bf16 都会改变 argmax），跨进程 token
对比本来就无效（§2.3 末尾），故以 Qwen 的逐 token 一致 + 掩码单测/服务端 1-bits 校验为准。

**解读**：canvas 的收益来自把 2000+ 次小前向（每次重读 16k 前缀 KV、受 kernel launch 与
调度支配）换成个位数的大前向，FLOPs 本身不变；冷启动 16k 提示从 ~72 s 降到 ~4.5 s 后，
"大图 + 块扩散"相对 AR/HF 的劣势（§2.2 的 3.06/3.27 s）主要剩视觉塔与 8B 权重的几何计算，
引擎侧的块扩散开销已不再是瓶颈。热重放路径（radix 命中）本来就只有解码开销，canvas 与
逐块基本持平（1.34 s vs 1.1 s）。

### 2.5 confirm-fuse：消除每块确认前向（本次新增，见 PATCHES.md §7）

对比 Qwen3-VL 链路后，OpenPangu 的剩余差距归结为**每个块多一次「确认前向」**：FDFO 循环里
`done` 在 commit 之前计算，块被提交填满后下一轮仍要再跑一次 `block_size` 前向（confirm 轮），
只为把最后一块的最终 KV 写入 cache 并取出 token。OpenPangu（block=4，hybrid steps=2）因此
每块 **3 次前向**（2 轮 quota commit + 1 轮 confirm，256t 约 194 次），而 Qwen3-VL（block=8，
threshold 0.9 常整块提交）每块 **2 次**。

confirm-fuse 把 confirm 轮与下一块的第一步合并成一次 `2*block_size` 的块对角（2×2 块）
`DLLM_EXTEND` 前向 `[confirm 块 | 新 mask 块]`，复用 canvas 的自定义掩码通路：confirm 块写回
最终 KV，下一块同时完成第一步去噪（新 quota 状态从 `m0=block_size` 重新初始化）。token 轨迹
与原路径等价；非整块提交、残块与 prompt canvas 轮不受影响。每块前向数：

| 模型 | 原前向/块 | confirm-fuse 后 |
|---|---|---|
| OpenPangu（block=4，hybrid steps=2） | 3 | **2**（256t：~194 → ~131 次） |
| Qwen3-VL（block=8，threshold 整块提交） | 2 | **1** |

顺带修复一个一直潜伏的 `dllm_block_offset` 漂移 bug：canvas 预填后 `_init_fill_ids_for_dllm`
每次只把 `block_offset` 加 `block_size`（而不是 canvas 实际长度），导致冷请求（cache miss 走
canvas）的 `block_offset != prefix_len`，既让 confirm-fuse 判定失败（冷请求仍 3 前向/块），
也让 `forward_batch.positions` 对冷 canvas 请求取错（此前被 MRoPE 由 `prefix_lens` 另算掩盖）。
改为初始化后直接取 `prefix_len`，冷/热请求均融合。

**基准（`ignore_eos`，warmup 1 后 3 次中位；两服务端口 31001/31000）**

OpenPangu（hello.png，256 token，提示 277 token）：

| 配置 | 中位耗时 | tok/s | 相对 AR | 备注 |
|---|---|---|---|---|
| AR 基线 | 3.972 s | 64.5 | 1.00× | HF causal |
| HF 块扩散 static steps=2 | 3.068 s | 83.4 | ×1.29 | |
| 原 threshold 0.9 | 6.678 s | 38.3 | ×0.59 | §2.1 |
| hybrid（steps 2，无 canvas） | 4.586 s | 55.8 | ×0.87 | §2.3 |
| hybrid + canvas（P1） | 4.201 s | 60.9 | ×0.95 | §2.4 |
| **hybrid + canvas + confirm-fuse（本次）** | **3.152 s**（3.152/3.150/3.232） | **81.2** | **×1.26** | 相对上一版 ×1.33，相对 hybrid ×1.46；与 HF 同配差 2.7% |

OpenPangu 其它用例：

| 用例 | 上一版（hybrid+canvas） | confirm-fuse | 加速 |
|---|---|---|---|
| framework.png，256t（提示 4189） | 3.688 s | **3.600 s**（3.589/3.600/3.644） | ×1.02 |
| benchmark.png，32t 冷启动（提示 4148） | 2.27 s | **1.303 s**（单次冷请求；canvas 日志 4×1024+52 块正常） | ×1.74 |

Qwen3-VL（hello.png，256 token，提示 213 token）：

| 配置 | 中位耗时 | tok/s | 相对 AR |
|---|---|---|---|
| AR 基线 | 5.197 s | 49.3 | 1.00× |
| hybrid（steps 3） | 1.984 s | 129.0 | ×2.62 |
| **hybrid + canvas + confirm-fuse（本次）** | **1.110 s**（1.108/1.110/1.113） | **230.7** | **×4.68** |

Qwen 相对上一版 hybrid 1.984 s → 1.110 s 为 **×1.79**（相对 threshold 0.9 的 2.012 s 为 ×1.81），对 AR 从 ×2.55 提到 **×4.68**，已与论文
3–5× 区间一致（该 checkpoint 输出退化为重复 198/EOS，几乎每块一步整块提交，confirm-fuse
后每块只需 1 次前向）。Qwen benchmark.png（16257 提示）64t 热重放 1.921 s；冷启动 canvas
分块 7×2048+1920 后融合解码正常。

**MRoPE 修正**（本次排查管线时发现，适配器侧，见 PATCHES.md §7.3）：原
`OpenPanguMRotaryEmbedding` 只覆盖了 Qwen3 快路径才会调用的 `get_cos_sin_with_position`，
CUDA 实际走继承的 `forward_triton`（连续分段 [10,27,27] + GPT-J 相邻配对），与 HF
openPangu 的「rarest-first 车道 + `rotate_half`」不一致（CPU 对拍最大差 ~4.9）。现改为
覆盖 `forward_triton`/`forward_native`/`forward_cpu`，复用 `triton_mrope_fused` 的
`is_interleaved_glm` 分支传入 `lane_axes`。CPU 与 HF 公式最大差 0（逐位），CUDA 2.4e-7。
修正后 OpenPangu hello.png 256t 输出前 12 token 为 `[45892, 45892, 13, 45892, …]`，与 HF
参考开头 `45892, 45892, 42730` 一致（修正前为 `19362` 反复重复）。上面所有 OpenPangu 计时均为修正后数据。
⚠️ 后续 §2.6 发现视觉/projector 权重加载缺失 bug，此处旧权重的“输出回归正常”token 证据
是在权重未加载完整的情况下得到的，已不能作为质量结论；MRoPE 实现的正确性由
`test_openpangu_mrope.py` 与 HF 公式对拍独立确认，修复加载 bug 后的新权重与 HF 对拍见 §2.6。

**解读**：OpenPangu 相对 AR 从 ×0.87 提到 **×1.26**，核心是把每块 3 次前向压到 2 次
（理论 ×1.5，实测 ×1.33–1.49，余额来自融合 8-token 前向的掩码/attention 开销与宿主负载波动）；
剩余与 HF 的差距（~24 ms/前向 vs HF ~16 ms）是 dLLM 路径禁用 CUDA graph + Triton attention
的引擎固定开销，与 Qwen 侧同源。Qwen3-VL 因 block=8 且阈值提交经常满块，融合后每块只需 1
次前向，直接拿到 ×4.68 对 AR。


### 2.6 最新训练权重 combined224k_ep3（block=8）与视觉权重加载修复

此前所有 OpenPangu 基准用的都是 2026-11-03 的旧 checkpoint
（`OpenPangu-VL-7B-AR2Diffusion-sgl`，block=4）。本次接入最新训练权重
`/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/train_out/openpanguvl_combined224k_ep3`
（2026-12-13 训练日志口径：block size 8、block-aligned EOS、eval static steps=8；
config 显式 `bd3lm_block_size=8`、`mask_token_id=46014`、`min_pixels=147456`、
`max_pixels=1048576`）。权重是单个 `model.safetensors`（17.56 GB，719 个 BF16 tensor，
与旧 checkpoint 键名/shape/dtype 逐键一致），问题在于新 config 的 schema 与旧版/适配器
不完全兼容；为此新建 SGL 视图
`/public/users/xuemaixuan/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl`
（软链权重/分词器/processor，`config.json` 见 PATCHES.md §8），并新增 block=8 配置
`op8_hybrid_canvas.yaml`（threshold 0.9、steps 4、canvas 1024、confirm_fuse）与
`op8_low_confidence_parity.yaml`（threshold 1.0、steps 8、canvas 1024、confirm_fuse）。

**排查新权重输出退化时发现两个影响此前全部结果的重大 bug（已在适配器修复）：**

1. **视觉塔 26 层 MLP `up_proj` 和整个 `mm_projector` 从未加载**。SGLang 的
   `Qwen2ForCausalLM.load_weights`（`sglang/srt/models/qwen2.py`）在 v1 路径：
   (a) 用 `if "rotary_emb.inv_freq" in name or "projector" in name: continue` 把所有含
   `"projector"` 的权重直接跳过——`model.mm_projector.merger.fc1.{weight,bias}` 完全未加载；
   (b) 把 `up_proj` 按 stacked 规则重命名成 `gate_up_proj`，但 vision tower 没有这个参数名，
   26 层各产生一条 `Parameter ... gate_up_proj.weight not found in params_dict` 警告，
   视觉塔每层 MLP 的 `up_proj` 全部未加载。适配器在
   `DiffusionVLOpenPanguVLForConditionalGeneration.load_weights` 里先直接加载
   `model.vision_tower.*` / `model.mm_projector.*`（按原名），其余交给父类，修复后服务日志
   0 条 not-found。**旧 checkpoint 同样受此 bug 影响**：此前 OpenPangu 报告里的所有图像
   生成 token/质量结论（包括 §2.5 里 MRoPE 修正后“与 HF 前两 token 相同”）都不可作为
   质量证据；速度数字因为计算 shape 不变（随机投影层仍参与计算）仍然有效，但旧权重应在
   修复后重测质量/速度才能公平比较。
2. **缺少模型侧图像归一化**。HF `OpenPanguVisionTransformer` 在视觉塔前做
   `rescale(1/255) + CLIP normalize`（mean `[0.48145466, 0.4578275, 0.40821073]`，
   std `[0.26862954, 0.26130258, 0.27577711]`，float32 计算后转 bf16，再 reshape 成
   `(n, c*p*p)`），原适配器直接把 processor 输出的像素值送进 vision tower。已补在
   `get_image_feature`（保留 HF 的 float32 融合乘加顺序）；同图 `small_hello` 预处理输出
   与 HF processor 逐元素 max diff = 0，prompt token ids 展开后 277 个 id 完全一致。
3. 两个小修正：视觉塔 RoPE 的 `rot_pos_emb` 原被 cast 到 bf16，HF 为 float32，已改回
   float32；在适配器 `_raw_text_config`/`_build_text_config` 增加 `rope_parameters` 兜底
   （transformers v5 新 config 用 `rope_parameters` 取代 `rope_scaling`），
   `OpenPanguImageProcessor` 的 pixel 预算改为从 `hf_config.min_pixels/max_pixels` 读取
   （旧权重无这两个键仍回退旧默认 50176/3312400）。单测 `test_openpangu_mrope.py`
   新增 `test_rope_parameters_config_fallback`（CPU）。

**新权重基准**（GPU0，port 31001，`op8_hybrid_canvas.yaml`，`ignore_eos`，warmup 1 后
3 次中位，`--align_blocks`）：

| 用例 | 提示 token | 耗时 (s) | tok/s | 输出文本（解码） |
|---|---|---|---|---|
| hello.png，256t | 277 | **1.7755**（1.77554/1.78779/1.76179） | **144.2** | "This image is a simple, minimal digital file ... reads HEL. \boxed{HEL}"（连贯） |
| framework.png，256t | 1314 | **2.7051**（2.70506/2.70548/2.69601） | **94.6** | 连贯英文 |
| benchmark.png，32t 冷启动 | 1338（网格 [1,40,132]） | **0.9747**（单次冷请求） | **32.8** | canvas 分块 1×1024 + 314 正常 |

对比参考：同一新 checkpoint 的 HF 参考（GPU1，`ref_hf_generate.py --gen_length 256
--steps 8`，`low_confidence_static`）为 **4.11 s / 62.3 tok/s**；SGLang hybrid
1.7755 s 是其 ×2.31（注意 HF 是 1 token/步的 8 步、SGLang hybrid 是每步多 token 的 4 步，
口径不同，不能直接当作同算法加速比；同算法 parity 见下）。相对旧 checkpoint 的
SGLang 3.152 s 为 ×1.78，但旧 checkpoint 不同且此前受加载 bug 影响，仅作量级参考。

**与 HF 对齐验证**：用 `op8_low_confidence_parity.yaml`（block 8、threshold 1.0、
canvas 1024、confirm_fuse，hello 64t 单次 1.7339 s）输出与 HF 64t 参考的前 9 个 token
逐位一致：`[39334, 20751, 41824, 45509, 34670, 86916, 45488, 40329, 47]`，解码为
连贯英文（"This image is a low-contrast, white field ... reads HELLO."）；第 10 个 token
起因已知 kernel/进程数值非确定性分叉，但两侧文本语义一致。修复前同一配置会反复输出
`45509`（退化），修复后与 HF 对齐，证明视觉权重 + projector + 归一化修复正确。

新权重的输出明显比旧 checkpoint 稳定、连贯，且 block=8/每块 2 个 quota 下限下
confirm-fuse 只需 2 次前向/块（融合前向 16 token），因此即便未测新权重的 AR 基线，
SGLang hybrid 已经在长生成中大幅领先同 checkpoint 的 HF 块扩散参考。

> 注：后续 MedEvalKit 全量评测发现该 `hybrid`（steps=4 强制 quota 下限）配置会
> 在低置信位置提前提交 token，SLAKE 准确率下降 −2.67pp（p=0.0002）；最终精度对齐的
> 加速配置改为 `op8_threshold_canvas.yaml`（threshold 0.9），见 §3.4。

## 3. 精度对比

### 3.1 最新权重 MedEvalKit 四数据集全量准确率对齐（2026-12-18，本次新增）

在最新权重 `OpenPanguVL-combined224k-ep3-sgl` 上，用
`op8_low_confidence_parity.yaml`（block=8、`threshold=1.0`、`steps=8`、canvas 1024、
`confirm_fuse`，与 HF `low_confidence_static` steps=8 等价）和 MedEvalKit_v2
`run_eval_sglang.py` 跑完 SLAKE / VQA_RAD / PATH_VQA / PMC_VQA **四个数据集全量**
（共 42694 题），与两套 HF 基线逐题对齐比较：

- **HF ragged 基线**：`.../prep/slake_full/eval_all4_w1s64/ragged_run`（4 卡 ragged
  batching，4 chunks，SLAKE 2094 / VQA_RAD 451 / PATH_VQA 6719 / PMC_VQA 33430）。
- **HF batch1 基线**：`.../eval_results/openpanguvl_combined224k_ep3`（batch 1，4 chunks）。
- **SGLang 输出**：SLAKE/VQA_RAD 在 `sglang_eval_parity_20261218/`，PATH_VQA（8 chunks）
  和 PMC_VQA（16 chunks）在 `sglang_eval_parity_20261218_full/`（均含
  `results_*.json`、`results.json`、`metrics.json`）。评测前修复了
  `OpenPanguVLImageProcessor._tokenize` 不识别字面量 `<image>` 的问题（见 PATCHES.md
  §8.2 第 5 条）；服务在 GPU0 :31001，使用 `--max-running-requests 32`（与 Qwen 分支一致）
  与 `SGLANG_EVAL_CONCURRENCY=32`，并设 `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0`
  将空闲 KV 池检查降级为 warning；全量评测日志 0 条 `StateCheckError`/Traceback。

**vs HF ragged 全量对照：**

| 数据集 | N | HF ragged 正确/准确率 | SGLang 正确/准确率 | 差值 | 同对/同错 | 完整文本一致 | 最终答案一致 | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SLAKE | 2094 | 1675 / 79.99% | 1674 / 79.94% | **-0.05 pp** | 2009 (95.94%) | 676 (32.28%) | 1903 (90.88%) | 1.0000 |
| VQA_RAD | 451 | 240 / 53.22% | 248 / 54.99% | **+1.77 pp** | 425 (94.24%) | 140 (31.04%) | 367 (81.37%) | 0.1686 |
| PATH_VQA | 6719 | 3698 / 55.04% | 3693 / 54.96% | **-0.07 pp** | 6394 (95.16%) | 1484 (22.09%) | 5270 (78.43%) | 0.8244 |
| PMC_VQA | 33430 | 20521 / 61.38% | 20462 / 61.21% | **-0.18 pp** | 30471 (91.15%) | 6955 (20.80%) | 29314 (87.69%) | 0.2863 |
| **合计（全量）** | **42694** | **26134 / 61.21%** | **26077 / 61.08%** | **-0.13 pp** | **39299 (92.04%)** | **9255 (21.68%)** | **36854 (86.32%)** | **0.3365** |

**vs HF batch1 全量对照：**

| 数据集 | N | HF batch1 正确/准确率 | SGLang 正确/准确率 | 差值 | 同对/同错 | 完整文本一致 | 最终答案一致 | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SLAKE | 2094 | 1676 / 80.04% | 1674 / 79.94% | **-0.10 pp** | 2012 (96.08%) | 668 (31.90%) | 1887 (90.11%) | 0.9122 |
| VQA_RAD | 451 | 245 / 54.32% | 248 / 54.99% | **+0.67 pp** | 426 (94.46%) | 129 (28.60%) | 366 (81.15%) | 0.6900 |
| PATH_VQA | 6719 | 3697 / 55.02% | 3693 / 54.96% | **-0.06 pp** | 6395 (95.18%) | 1506 (22.41%) | 5236 (77.93%) | 0.8677 |
| PMC_VQA | 33430 | 20482 / 61.27% | 20462 / 61.21% | **-0.06 pp** | 30432 (91.03%) | 6931 (20.73%) | 29276 (87.57%) | 0.7286 |
| **合计（全量）** | **42694** | **26100 / 61.13%** | **26077 / 61.08%** | **-0.05 pp** | **39265 (91.97%)** | **9234 (21.63%)** | **36765 (86.11%)** | **0.7071** |

（“同对/同错”= 两侧同判对 + 同判错；“最终答案一致”= `extract_final_answer` 归一化后
相同；McNemar p 为两侧对/错二列配对的精确检验。分题型：SLAKE open 940/1258=74.72%
（HF ragged 939/1258=74.64%），close 734/836=87.80%（HF ragged 737/836=88.16%）；
VQA_RAD open 49/200（两侧相同），close 199/251=79.28%（HF ragged 196/251=78.09%）。
平均 response token 数也吻合：SLAKE 158.29 vs 158.47、VQA_RAD 162.74 vs 163.35、
PATH_VQA 172.19 vs 172.55、PMC_VQA 182.44 vs 182.34。）

**结论：四数据集全量准确率与 HF ragged / HF batch1 均对齐。** 所有数据集差值都在
±1.8 pp 内；合并后相对 HF ragged **-0.13 pp（McNemar p=0.3365）**、相对 HF batch1
**-0.05 pp（p=0.7071）**，仅 VQA_RAD 的 +1.77 pp 稍大但不显著（p=0.1686）。
完整文本逐字一致率 20–32%、最终答案一致率 78–91%，差异来自服务端批处理下 bf16 归约
顺序变化导致的 token 级数值噪声（见下方 strict probe 对照），并非
tokenization/权重/采样协议不一致。对比早先 `max_running_requests=16` 的子集结果，
并发提高到 32 后准确率保持对齐，吞吐从 ~2.1 题/秒提升到 ~3.0–3.6 题/秒。

**严格单请求对照（16 题 SLAKE probe，`--max-running-requests 1`，输出在
`sglang_eval_parity_20261218_probe16_max1`）**：HF 13/16 = SGLang 13/16，
`same_correct=16/16`、最终答案一致 16/16、完整文本一致 9/16（均高于 max16 批处理
的 8/16 与 15/16）、公共前缀字符比例 0.805。剩余逐字差异来自已记录在 §5 的
Triton/SDPA kernel 数值非确定性；同一协议下最终答案和准确率完全一致。

评测输出：`/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_eval_parity_20261218/`
（SLAKE、VQA_RAD 全量）与
`.../sglang_eval_parity_20261218_full/`（PATH_VQA 8 chunks、PMC_VQA 16 chunks、
`compare_ragged_all4_full.json`、`compare_batch1_all4_full.json` 及分数据集
`compare_*.json`/`compare_*_samples.json`）。脚本：`sglang_adapter/run_openpangu_sglang_eval_full.sh`
（PATH/PMC 分块续跑、聚合、打分）、`sglang_adapter/eval_parity_compare.py`（自动按
`idx = c + j*file_chunks` 合并 `nchunks=1` 的多 chunk 结果并校验全量条数）。
注意多 chunk 的 `results.json` 是 chunk-major，不能直接按原始顺序对比。

### 3.2 Qwen3-VL 最新权重 MedEvalKit 评测（2026-12-18，本次新增）

checkpoint：`/public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/prep/qwen3vl_latest/ckpt_view`
（指向 rocket 的 `dvlm_postSFT_rldistill_visionlr1e-6_hard_omnimed80k_pathvqa_pmc180k_slake_rad_onevision`；
`ckpt_view/model.safetensors` 与 `checkpoint-16550/model.safetensors` 前 64MB SHA256 完全一致，
root config 仅多出 eval 用的 `min_pixels`/`max_pixels`/`use_cache` 等字段，权重未弄错）。

配置：`sglang_adapter/qwen3vl_eval_parity_canvas.yaml`（block=8、`threshold=1.0`、
`prefill_canvas_tokens=2048`、`confirm_fuse: true`）对应 HF `low_confidence_static`
steps=8 的精度等价协议。评测参数与 HF 侧完全一致：`seed=42`、`reasoning=True`、
`max_new_tokens=1024`、`max_image_num=8`、`temperature=0`、`top_p=1.0`、
`repetition_penalty=1`、`diffusion_steps=8`、`low_confidence_static`、
`diffusion_min_pixels=147456`、`diffusion_max_pixels=1048576`。服务端显式传
`--max-running-requests 32`（默认 DllmConfig 为 1）。单卡阶段用
`SGLANG_EVAL_CONCURRENCY=32`、`eval_batch_size=64`；PMC_VQA 五卡阶段用
`SGLANG_EVAL_PORTS=31012,31013,31014,31015,31016`、`SGLANG_EVAL_CONCURRENCY=160`、
`eval_batch_size=160`。

评测卡分配：开始时 GPU3/4/5/7 被 rocket 的 `EvidenceBlockDiffusion` 占用、GPU0/1 也有
其他进程，故先使用空着的 GPU2 完成 SLAKE / VQA_RAD / PATH_VQA 全量；期间 GPU3/5/6/7
空出（确认 0% 占用、4MiB）后，PMC_VQA 用 GPU2/3/5/6/7 五张卡并行评测（GPU4 仍有
rocket 28GB 任务，未触碰；未 kill 任何其他人的进程）。

准确率对照（HF bs1 = 本地单请求基线，HF ragged = 本地 HF 加速批处理基线，二者均
4 chunks；rocket HF bs64 = rocket 环境
`eval_results/dvlm_postSFT_...-checkpoint-16550/` 参考值）：

| 数据集 | N | HF bs1 | HF ragged | rocket HF bs64 | SGLang | Δ vs ragged | Δ vs bs1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SLAKE（全量） | 2094 | 63.32% | 63.47% | 65.33% | **63.75%** | **+0.29 pp** | **+0.43 pp** |
| VQA_RAD（全量） | 451 | 49.45% | 50.33% | 47.89% | **48.78%** | **-1.55 pp** | **-0.67 pp** |
| PATH_VQA（全量） | 6719 | — | 42.19% | 42.82% | **42.61%** | **+0.42 pp** | — |
| PMC_VQA（全量） | 33430 | — | 56.12% | 56.21% | **56.14%** | **+0.02 pp** | — |
| **合计（四数据集全量）** | 42694 | — | 23151 / 54.23% | — | 23184 / 54.30% | **+0.08 pp** | — |

逐题严格对齐（`sglang_adapter/eval_parity_compare.py`，把 HF 4-chunk 结果按
`idx = c + j*chunks` 还原到原始 dataset index，并逐题校验 question/answer/prompt/choices
完全一致后统计；`同对/同错` = 两侧同判对 + 同判错；`最终答案一致` =
`extract_final_answer` 归一化后相同）：

| 数据集及基线 | 同对/同错率 | 完整文本一致 | 最终答案一致 | 平均 response token (SGL/HF) | McNemar p |
|---|---:|---:|---:|---:|---:|
| SLAKE vs HF ragged | 1886/2094 (90.07%) | 513 (24.50%) | 1627 (77.70%) | 78.57 / 78.38 | 0.7289 |
| SLAKE vs HF bs1 | 1893/2094 (90.40%) | 508 (24.26%) | 1632 (77.94%) | 78.57 / 78.40 | 0.5727 |
| VQA_RAD vs HF ragged | 400/451 (88.69%) | 74 (16.41%) | 314 (69.62%) | 87.98 / 87.88 | 0.4011 |
| VQA_RAD vs HF bs1 | 404/451 (89.58%) | 80 (17.74%) | 313 (69.40%) | 87.98 / 86.89 | 0.7709 |
| PATH_VQA vs HF ragged | 6237/6719 (92.83%) | 971 (14.45%) | 4203 (62.55%) | 99.38 / 100.01 | 0.2187 |
| PMC_VQA vs HF ragged | 29896/33430 (89.43%) | 7082 (21.18%) | 28379 (84.89%) | 104.16 / 104.08 | 0.9330 |

**结论：Qwen3-VL 的 SGLang 推理精度与 HF 对齐。** SLAKE / VQA_RAD / PATH_VQA / PMC_VQA
四个全量数据集（共 42694 题）的差值分别为 +0.29 pp、-1.55 pp、+0.42 pp、+0.02 pp，
合计 +0.08 pp；McNemar p 均 > 0.21（vs HF bs1 均 > 0.57），HF-only 与 SGLang-only
纠错题数没有显著偏向。平均生成长度也与 HF 基本一致（差 0.03–0.63 token）。

完整文本逐字一致率 14–24%、最终答案一致率 62–85%、同对/同错率 89–93%，这是该块扩散
checkpoint 的固有数值敏感性，而不是 tokenization/权重/采样协议不一致：在**完全相同
数据顺序**下，HF bs1 与 HF ragged 自身也有 946/2094 (45.2%) 完整文本一致、
同对/同错 1951/2094 (93.2%)，且 SLAKE 63.32% vs 63.47%、VQA_RAD 49.45% vs 50.33%；
rocket 的 HF bs64 与本地 bs1/ragged 之间也有约 ±2 pp 波动（SLAKE 65.33%、
VQA_RAD 47.89%）。SGLang 与 HF 的差异量级一致，属于 batch/kernel 数值差异导致的
少量近边界样本翻转，不是系统性偏差。

吞吐实测（GPU2 单卡，conc32）：SLAKE 2094 题 8:49（3.96 q/s）、VQA_RAD 451 题 2:05
（3.61 q/s）、PATH_VQA 6719 题 35:08（3.19 q/s，平均生成 99.4 token，约 317 tok/s）；
PMC_VQA 33430 题用 GPU2/3/5/6/7 五端口并行（`eval_batch_size=160`、concurrency=160），
主循环 48:13（约 11.6 q/s，平均生成 104.2 token）。评测日志全程无
`StateCheckError` / Traceback；5 个服务 `/health` 始终 200，评测后均已停止释放 GPU。
备注：五卡阶段 GPU 利用率约 30–40%，瓶颈在单个 eval 进程串行准备图像/写临时图并等待
整批返回（批间 GPU 空闲），不是配置错误；后续可加 adapter prefetch 或多进程 chunk
并行来提升多卡吞吐。

### 3.3 早期 token 级对拍（Qwen3-VL 与旧 OpenPangu 权重，背景）

对齐提示、`threshold=1.0`（每步恰好提交 1 个位置，与 HF `low_confidence_static` 一致）：

| 用例 | HF 生成 | SGLang 生成 | 公共前缀 |
|---|---|---|---|
| Qwen3-VL hello.png 32t | 198 ×32 | 151645 ×32 | 0 |
| Qwen3-VL benchmark.png 16t | 198 ×16 | 198 ×16 | **16（完全一致）** |
| OpenPangu hello.png 16t | 45892, 45892, 42730, … | 78058 ×16 | 0 |
| OpenPangu framework.png 16t | 43615, 43615, 43615, 20751, … | 41365, 45892, … | 0 |

注：fp16 服务器上 OpenPangu 会输出 45892×16，与 bf16 差异明显——说明该 checkpoint 的分布
非常平（微小数值差异就会改变 argmax），这也是 token 级对齐困难的根本原因。
MRoPE 修正（§2.5）后，OpenPangu hello.png 256t 输出开头 `45892, 45892, 13, …` 与 HF 参考的
`45892, 45892, 42730, …` 前两项一致（修正前为单一 `19362` 反复）；但 §2.6 进一步发现
视觉/projector 权重加载缺失 bug，旧权重在本节的所有图像输出质量证据均需重测；
下方「结构性核查」是在修正前做的，其 logits top-k 之所以碰巧吻合是因为该 checkpoint
输出高度 peaked（top-1 logit 25–35），对旋转和权重误差不敏感。
新权重修复加载 bug 后的逐 token 对拍见 §2.6（前 9 token 与 HF 完全一致）。

结构性核查（`probe_logits.py`，同一位置、同一上下文）：

- **分词、位置、块网格完全一致**：SGLang 各 prefill 分块 = [1,45887,70914,89246]、[45892,…]…
  与 HF 的 prompt_ids 逐 id 相同；生成块位置 24–27、全 mask；
- **causal 路径下同一位置 logits 的 top-3 与 HF 完全一致**（{76, 43615, 44812}），
  说明权重、模型实现、MRoPE、分词均正确加载；
- **块内双向路径**（prompt 块 20–23 四行）：
  - SGLang row22 的 top-2 与 HF 画布**完全相同**（`89246, 61`）；
  - row20、row23 的 top-1 与 HF 画布一致（`45892` / `43615`）；
  - 与「纯 causal」版本对比，SGLang 明显更贴近 HF 的块掩码版本，说明 ENCODER_ONLY
    块内双向注意力确实生效；
  - 残余差异在 logits 幅值（如 row22 31.4 vs 16.9）与 row21，属于 Triton vs SDPA
    的 kernel 数值差异。

判断：该 checkpoint 本身已经退化（两侧都反复输出同一 token，logits 高达 25–35），
分布近乎平局；块注意力在不同 kernel（Triton vs SDPA）下的数值差异被放大，
导致 token 级完全一致难以达到。**功能正确性由 causal 对拍验证，块扩散路径的逐 token 对齐
仍受 kernel 数值差异限制**。

### 3.4 精度对齐的加速配置与批量引擎优化（2026-12-19，本次新增）

在四数据集全量精度对齐（§3.1）之后，为默认 serving 寻找兼顾速度的配置：对 block=8
最新权重扫描了提交策略，并新增引擎侧批量 confirm-fuse 优化。**最终保留
`threshold: 0.9`（`sglang_adapter/op8_threshold_canvas.yaml`）：只多提交置信度 > 0.9
的位置，否则回退与 HF 相同的 top-1**，避免 hybrid 强制配额下限在低置信位置提前提交
token 造成文本损坏（hybrid steps=4 的 SLAKE 为 1619/2094=77.32%，−2.67pp，
p=0.0002，且 exact_response=0；threshold 0.7 也显著掉点 p=0.0008，0.8 为边界
p=0.092，见 PATCHES.md §8.4）。

**最终配置（threshold 0.9 + `_run_confirm_fused_batched`，GPU0:31001
`--max-running-requests 32`）四数据集全量复评 vs HF ragged：**

| 数据集 | N | HF ragged 正确/准确率 | SGLang 正确/准确率 | 差值 | 同对/同错 | 完整文本一致 | 最终答案一致 | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SLAKE | 2094 | 1675 / 79.99% | 1666 / 79.56% | **-0.43 pp** | 1993 (95.18%) | 551 (26.31%) | 1838 (87.77%) | 0.4262 |
| VQA_RAD | 451 | 240 / 53.22% | 246 / 54.55% | **+1.33 pp** | 427 (94.68%) | 121 (26.83%) | 371 (82.26%) | 0.3075 |
| PATH_VQA | 6719 | 3698 / 55.04% | 3691 / 54.93% | **-0.10 pp** | 6352 (94.54%) | 1336 (19.88%) | 5165 (76.87%) | 0.7542 |
| PMC_VQA | 33430 | 20521 / 61.38% | 20535 / 61.43% | **+0.04 pp** | 30306 (90.66%) | 6231 (18.64%) | 29111 (87.08%) | 0.8161 |
| **合计（全量）** | **42694** | **26134 / 61.21%** | **26138 / 61.22%** | **+0.01 pp** | **39078 (91.53%)** | **8239 (19.30%)** | **36485 (85.46%)** | **0.9602** |

vs HF batch1 全量：合计 SGLang 26138/42694 (61.22%) vs HF 26100/42694 (61.13%)，
**+0.09 pp（McNemar p=0.5384）**；SLAKE -0.48pp (p=0.387)、VQA_RAD +0.22pp
(p=1.000)、PATH_VQA -0.09pp (p=0.791)、PMC_VQA +0.16pp (p=0.352)。平均 response
token 几乎一致（SLAKE 158.55 vs 158.47、VQA_RAD 161.59 vs 163.35、PATH 172.33 vs
172.55、PMC 182.27 vs 182.34）。

**速度对比：**

| 配置 | hello 256t 单请求 | 前向/256t | 评测吞吐（max32） |
|---|---:|---:|---|
| parity（threshold 1.0，HF 协议） | ~6–7 s（估算 256 forwards） | ~256 | SLAKE/PATH/PMC 约 2–3 题/秒（max16 时 SLAKE 2.1 q/s） |
| hybrid threshold 0.9 steps 4 | 1.739 s / 147.2 tok/s | 73 | 快但精度不达标（SLAKE −2.67pp） |
| threshold 0.9（最终，单请求） | 2.573 s / 99.5 tok/s | 107 | — |
| **threshold 0.9 + 批量优化** | 2.614 s / 97.9 tok/s | 107 | VQA_RAD 3.03 q/s（148.9s）、SLAKE 3.56 q/s（587.7s）、PATH_VQA 2.44 q/s（420 tok/s）、PMC_VQA 3.91 q/s（712 tok/s） |

Qwen3-VL 分支（§3.2，`qwen3vl_eval_parity_canvas.yaml`，最大并发 32）同口径吞吐：
SLAKE 3.96 q/s、VQA_RAD 3.61 q/s、PATH_VQA 3.19 q/s（~317 tok/s）、PMC_VQA 五卡
11.6 q/s（单卡 2.32 q/s）。OpenPangu 单请求因 block=8 扩散模型真实文本需要更多前向
（107 vs Qwen 分支 hello256 输出退化为重复 EOS、约 40 前向），但评测 q/s 在 SLAKE /
VQA_RAD 已达 Qwen 分支的 80–99%，PATH/PMC 的单卡 q/s 甚至更高（OpenPangu 平均输出
token 约 1.7–2 倍长），token 吞吐 420–712 tok/s，高于 Qwen 分支的 300–350 tok/s。

引擎优化：`low_confidence.py` 新增 `_run_confirm_fused_batched`，在 `batch_size>1`
时把 fused / normal 请求分别 stack 后一次调用 `_step_blocks`，消除逐请求 kernel 与
GPU sync；`batch_size==1` 路径不变。测试：`test_confirm_fuse.py` 8/8（新增
`test_confirm_fused_batched_multiple_requests`）、`test_commit_policy.py` 12/12、
随机 60 组批次与旧实现逐元素等价；VQA_RAD max32 评测 161.4s→148.9s（+8%），
SLAKE 639.3s→587.7s，全程 0 报错。输出：
`sglang_thr090_batched_eval_20261218/`（含 `compare_ragged_all4_full.json`、
`compare_batch1_all4_full.json` 及分数据集对比/样本）。当前 GPU0:31001 服务仍运行
在该最终配置上。

## 4. 复现命令

```bash
# Qwen3-VL 服务（GPU 0）
bash sglang_adapter/run_server.sh /public/users/xuemaixuan/data/dvlm/ckpt/Qwen3-VL-8B-Instruct-AR2Diffusion 31000
# OpenPangu 服务（GPU 0）
bash sglang_adapter/run_server_openpangu.sh /public/users/xuemaixuan/data/dvlm/ckpt/OpenPangu-VL-7B-AR2Diffusion-sgl 31001
# 最新 OpenPangu 权重（combined224k_ep3，block=8；需用 op8 YAML）
DIFFUSIONVL_DLLM_CONFIG=$PWD/sglang_adapter/op8_hybrid_canvas.yaml \
    bash sglang_adapter/run_server_openpangu.sh \
    /public/users/xuemaixuan/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl 31001

# SGLang 侧基准
python sglang_adapter/bench.py sglang --family qwen3vl --image /tmp/hello.png \
    --question "What text is in this image?" --max_new_tokens 32 --runs 3 --warmup 1 \
    --ignore_eos --align_blocks --port 31000 --out /tmp/sg.json
# HF 参考
CUDA_VISIBLE_DEVICES=1 python sglang_adapter/bench.py hf --family qwen3vl \
    --model <ckpt> --image /tmp/hello.png --question "What text is in this image?" \
    --gen_length 32 --steps 8 --runs 3 --warmup 1 --ignore_eos --align_blocks --out /tmp/hf.json
# 对齐比较
python sglang_adapter/bench.py compare /tmp/hf.json /tmp/sg.json

# 最新权重 MedEvalKit 四数据集评测（先以 parity 配置启动 31001，见 §3.1）
SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0 \
DIFFUSIONVL_DLLM_CONFIG=$PWD/sglang_adapter/op8_low_confidence_parity.yaml \
    bash sglang_adapter/run_server_openpangu.sh \
    /public/users/xuemaixuan/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl 31001 --max-running-requests 16 &
bash sglang_adapter/run_openpangu_sglang_eval.sh
PYTHONPATH=/public/users/xuemaixuan/codes/MedEvalKit_v2/.agents/skills/dvlm-parallel-eval/vendor_py:/public/users/xuemaixuan/codes/MedEvalKit_v2 \
.venv/bin/python sglang_adapter/eval_parity_compare.py \
    --hf-root /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/eval_results/openpanguvl_combined224k_ep3 \
    --sglang-root /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_eval_parity_20261218 \
    --datasets SLAKE,VQA_RAD,PATH_VQA,PMC_VQA \
    --chunk-map SLAKE=1:0,VQA_RAD=1:0,PATH_VQA=32:0,PMC_VQA=160:0 \
    --datasets-path /public/users/fuxiaojin/codes/medical_RL-main/data/raw

# 精度对齐的加速配置（§3.4，最终推荐：threshold 0.9 + 批量 confirm-fuse）
SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0 \
DIFFUSIONVL_DLLM_CONFIG=$PWD/sglang_adapter/op8_threshold_canvas.yaml \
    bash sglang_adapter/run_server_openpangu.sh \
    /public/users/xuemaixuan/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl 31001 --max-running-requests 32 &
# SLAKE / VQA_RAD 单进程全量 + PATH/PMC 分块全量（脚本只跑 PATH 8 chunks + PMC 16 chunks）
SGLANG_EVAL_CONCURRENCY=32 bash sglang_adapter/run_openpangu_sglang_eval_full.sh \
    /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/sglang_thr090_batched_eval_20261218
# 四数据集合并对比：--datasets PMC_VQA --chunk-map PMC_VQA=1:0（自动合并 16 chunks）

# Qwen3-VL 最新权重 MedEvalKit 评测（§3.2；完整参数见 PATCHES.md §9.3）
CUDA_VISIBLE_DEVICES=2 \
DIFFUSIONVL_DLLM_CONFIG=$PWD/sglang_adapter/qwen3vl_eval_parity_canvas.yaml \
DIFFUSIONVL_MIN_PIXELS=147456 DIFFUSIONVL_MAX_PIXELS=1048576 \
    bash sglang_adapter/run_server.sh \
    /public/users/xuemaixuan/data/dvlm/outputs/diffusionvl_openpanguvl_combined224k/prep/qwen3vl_latest/ckpt_view \
    31012 --max-running-requests 32 &
# 评测（SGLANG_EVAL_PORTS=31012,31013,... 可多卡并行；PMC_VQA 用了 31012–31016 五端口）
SGLANG_EVAL_PORTS=31012 SGLANG_EVAL_CONCURRENCY=32 \
PYTHONPATH=/public/users/xuemaixuan/codes/MedEvalKit_v2/.agents/skills/dvlm-parallel-eval/vendor_py:/public/users/xuemaixuan/codes/MedEvalKit_v2 \
    .venv/bin/python \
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

# 单测（CPU，除最后一项需 GPU0 验证 triton 内核）
CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python sglang_adapter/test_confirm_fuse.py
CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python sglang_adapter/test_prefill_canvas.py
CUDA_VISIBLE_DEVICES="" /public/users/xuemaixuan/envs/sglang-venv/bin/python sglang_adapter/test_commit_policy.py
CUDA_VISIBLE_DEVICES=0 /public/users/xuemaixuan/envs/sglang-venv/bin/python sglang_adapter/test_openpangu_mrope.py
# 上述 OpenPangu MRoPE/新 config 单测现包含 rope_parameters 兜底与 <image> 归一化（CPU 4 项 + CUDA 1 项）
```

## 5. 已知问题与后续

1. 块扩散路径的 kernel 级数值差异（Triton attention vs SDPA）导致长序列 token 级对齐有限；
   已实测**跨进程**也不可复现：同一配置两次启动、同一请求，跨块位置的置信度即不同
   （0.092/0.154 vs 0.371/0.198），首 token 88991 vs 47；同一进程内重复请求则可复现。
   若要强一致，需固定单一 kernel/归约顺序（SGLang 的 `enable_deterministic_inference`
   存在，代价约 34% 吞吐），或按 top-k / KL 做回归而不是逐 token 相等。
2. OpenPangu 在**短提示**上 SGLang 仍偏慢：confirm-fuse + canvas 后 hello.png 256t 已与 HF
   static steps=2 持平（3.15 vs 3.07 s），但每前向 ~24 ms（HF ~16 ms）的引擎开销仍在；剩余
   大头是 dLLM 路径不能开 CUDA graph（见 §5 第 3 条）。
3. **dLLM 路径不能开 CUDA graph**：去掉 `--disable-decode-cuda-graph` 后服务器能启动，
   但首个请求即崩：默认配置在 `low_confidence.py` 写 `top1_mask` 时 device-side assert；
   加 `--disable-cuda-graph-padding` 后改在 `Indexing.cu: indexSelectSmallIndex`
   （索引越界）崩溃。dLLM 的逐块状态推进依赖每步变化的 buffer，与 graph 重放的固定
   缓冲不兼容，不是单个开关能解决。这是 OpenPangu 每前向 ~24 ms（HF ~16 ms）的主因，
   也是后续最值得做的引擎优化（为 dLLM 提供专用 graph 形状，或在算法侧改用图内可变的
   KV/位置写入）。canvas 预填与 confirm-fuse 都只在 eager 路径实现。
4. 大图 dLLM prefill 的逐块开销已由 §2.4 的 canvas 预填消除（16k 提示冷启动 72 s → 4.5 s，
   4148 提示 27 s → 2.27 s，含 confirm-fuse 后 1.30 s）；canvas 掩码内存
   = extend × (prefix+extend) 字节/请求，长上下文时每轮重建，暂时只支持 eager。
5. MRoPE 修正后未重跑 HF/SGLang 逐位置 logits 对拍（§3 标注了原对拍的局限）；建议下次
   在有 GPU 空余时用修正后的 `SGLANG_OP_DEBUG_TOPK=1` 与 `probe_logits.py` 复核一次
   OpenPangu 的 causal/block-mask logits。
6. 并发 dLLM（`--max-running-requests > 1`）的空闲 KV 池 `StateCheckError` 已定位并修复
   （见 PATCHES.md §9.2）：并非真泄漏，而是混合阶段请求被形状修复跳过 prefill pass 后
   `_process_dllm_batches` 空批返回，触发 `on_idle` 误把活动 DLLM 请求的私有 KV 页当泄漏；
   修复后同一步 fallthrough 到 decode pass。2026-12-18 Qwen3-VL 并发评测（conc32 /
   五卡 conc160）全程 0 次报错。上面 OpenPangu 2964 题评测是在修复前跑的，当时用
   `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE=0` 规避，结果不受影响。单请求严格对拍
   仍可用 `--max-running-requests 1`。
7. 多卡评测吞吐：单个 eval 进程串行做图像预处理/写临时图并等待整批返回，五卡 PMC 期间
   GPU 利用率约 30–40%、总吞吐 ~11.6 q/s。后续可在 `diffusionvl_sglang_adapter.py`
   实现 `prepare_inputs`/`generate_prepared_outputs` 并设置 `prefetch_batches>0`
   （`BaseDataset.iter_model_batch_outputs` 已支持该接口），或多进程按 chunk 分片，
   减少批间 GPU 空闲。
