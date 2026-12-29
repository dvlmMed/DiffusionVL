# dLLM 推理加速：文献调研与落地方案（2026-12）

> 调研方式：6 个主题并行检索（arXiv / GitHub / OpenReview / 官方博客）→ 48 条候选去重为 46 条 →
> 逐条对抗核验（42 confirmed / 4 plausible，plausible 的偏差已在附录注明）→ 缺口补查 5 条。
> 2026 年后的数字多为厂商/作者自报，且集中在 LLaDA/Dream（全序列掩码）与 block=32 的文本模型上；
> 我们的场景是 **BD3-LM 块扩散（block=8/4）、batch=1、VLM、退化 checkpoint**，引用时都已标注适用条件。

## 0. 我们自己的五个瓶颈（后文的 P1–P5）

| 编号 | 现象 | 实测依据 |
|---|---|---|
| P1 | 长图 prefill 按块串行：16k 图像 token = ~2032 个 8-token prefill step，~35 ms/步 | 冷启动 72 s（缓存修复后）；HF 参考用一次 block-diagonal 前向 |
| P2 | dLLM 路径禁用 CUDA graph，每前向 ~31 ms（HF ~16 ms） | 开 graph 后首个请求崩：`top1_mask` device-side assert / `IndexSelect` 越界 |
| P3 | 提交率受限：threshold 0.9 下平均 ~2.5 token/步（block 8），论文级 3–5× 未达成 | Qwen3-VL 256 token：125.6 tok/s vs AR 49.3；OpenPangu 几乎 1 token/步 |
| P4 | OpenPangu block=4 并行窗口窄，训练时定死 | 256 token 时 SGLang ×0.59 vs AR |
| P5 | Triton vs SDPA 的 kernel 数值差异在近并列 logits（幅值 25–35）上翻转 argmax | causal 路径 top-3 完全一致、block 路径只到 top-1/2 |

**一个改变优先级的新事实（本机核实）**：我们装的 SGLang 版本比预期新——它已经包含
`ForwardMode.DLLM_EXTEND`、dLLM 专用的 `DecodeCudaGraphRunner`（注释写明在 graph 下运行
DECODE / TARGET_VERIFY / DLLM_EXTEND）、`srt/dllm/attention.py` 的 FA4/varlen 执行路径，以及
FlashInfer 的 `custom_mask` 支持。**P2 的"dLLM 不能开 graph"其实是"LowConfidence 算法的输入准备
不可捕获"**：`capture_input_preparation` 在 `algorithm/base.py` 默认 False，只有 `gemma4_renoise.py`
把它设为 True；再加上我们启动时固定传了 `--disable-decode-cuda-graph`。所以 P2 的第一步不是
换框架，而是把提交算法的输入准备 graph 化（或直接移植上游融合 kernel，见 3.3）。

## 1. 结论速览（按投入产出排序）

1. **P2**：参照 `gemma4_renoise` 把 LowConfidence 的逐步输入准备移入设备端 / 移植上游 #18810 的融合
   Triton kernel（把 softmax/argmax/threshold/fallback 融进一个 kernel，去掉每块 `.item()` 同步），
   再让 DLLM_EXTEND 走 `DecodeCudaGraphRunner`。上游同款改动：kernel 1.20→0.13 ms（~9×），
   端到端 +4.6%~+7.5%（H20、bs=1）。
2. **P1**：用 **FlashInfer `custom_mask`** 把 block-causal 掩码一次性喂给 prefill（我们环境里已有该 API，
   16k×16k bit-packed 掩码约 2 MB），把 ~2032 步降到 1 次（或 8–16 块一组的几次）forward；
   上游 roadmap #14199 也是同一方向（multi-block prefill + block-causal masking + piecewise graph）。
   注意只对最后一个块物化 lm_head，避免 16k×151k 的 logits 显存。
3. **P3（最便宜）**：提交策略三件套——静态配额 top-k（LLaDA 式 `k=⌊masked/steps⌋`，对 flat 分布
   直接生效）、OSDT 动态阈值（一次校准复用，+24%~50% tok/s）、KLASS/CreditDecoding 的
   "跨步稳定性 / trace credit"第二判据（+2.8×~5.5×，对欠自信模型有效）。均 training-free，
   落点是 `srt/dllm/algorithm/low_confidence.py` 加一种新模式或新算法 yaml。
4. **P4/P3（后训练）**：MBD-LM 的 Multi-Block Teacher Forcing 在**现有 checkpoint 上**后训练即可把
   每前向 token 数（TPF）从 3.47 提到 6.19 且精度不降；叠加 DMax 到 9.34（-1.02%）。OpenPangu
   若要把 block 4 真正放大，BARD 的"B=4 锚点 →（8,16,32）逐级合并蒸馏"与我们的起点完全匹配。
5. **P5**：Triton 与 SDPA 不可能逐位一致（不同归约顺序），文献里 kernel 选择甚至能让输出不连贯
   （PyTorch 博客）；可行做法是固定单一后端做 parity 回归，或开 SGLang 确定性模式
   （`enable_deterministic_inference`，本机存在）用 ~34% 性能换可复现。
6. **P1 互补**：视觉 token 压缩与 multi-block prefill 正交——VisionZip（保留 10% token，prefill 8×
   降低、~95% 性能）与 RedVTP（dLLM 专用、training-free、LLaDA-V +186% 吞吐）都能直接减负；
   但对密集文字/表格图像激进剪枝会伤 OCR，需用 benchmark.png 的 198×16 exact-match 做回归。

## 2. 分问题证据表

### 2.1 P1 —— 长图 prefill 从 2032 步到个位数

| 方法 | 来源 | 机制 | 宣称收益 | 对我们的适用性 / 风险 |
|---|---|---|---|---|
| FlashInfer `custom_mask`（gapfill，文档级） | FlashInfer 文档 v0.7.7 | paged/ragged prefill 的 `begin_forward` 接受 bool 或 bit-packed（1 bit/元素）掩码，softmax 前折进 score；block-causal 可编成一张位掩码 | 2032 步 → 1 次（或分组几次）forward；masked 路径比 dense causal 略慢 | **本机 flashinfer 已支持**；改动在 attention backend + dLLM prefill 调度；16k² bool≈33.5 MB、bit-packed≈2 MB；只对最后一块算 lm_head 控显存 |
| SGLang roadmap #14199 + PR #14203/#18810 | sgl-project/sglang | 维护者确认现状按块 prefill 是为了"输入长度固定、整条去噪循环可 full graph"；下一步 multi-block prefill（block-causal masking + 变长 prefill，走 FlashInfer）+ piecewise graph；#14203 已合入 `DLLM_EXTEND`（限 FlashInfer，`cuda_graph_bs=[1]`） | issue 未给数字；#18810 融合 kernel 使 loop 可 graph 化 | **本机版本已含 DLLM_EXTEND 与 dLLM graph runner**，需实测它是否已能承载多块 prefill（本调研无法确认）；若不能，按 #14199 方向补 |
| LMSYS LLaDA 2.0 博客（chunked-prefill 模板） | lmsys.org 2025-12-19 | 不改 fork engine，改 `chunked reqs`/`prefill adder`，让一个 compute cycle 装多个 32-token block（chunk 2K–16K）；block 内矩形双向 mask 对历史 context 与 chunked prefill 完全一致 | 16k prompt → 1–8 次 forward；LLaDA2.0-flash-CAP 500 TPS | 工程模板直接可抄；但博客自述 batching 仍在 review、非 block dLLM 未支持；与 custom_mask 方案互补 |
| FlexAttention / FlashMask | arXiv:2412.05496；arXiv:2410.01359（ICLR 2025） | block mask + `create_block_mask` 生成跳过全 mask tile 的 fused kernel；FlashMask 用 4 条 1D 向量编码列稀疏掩码 | 性能与手写 kernel 竞争；FlashMask SFT/DPO 端到端 1.65–3.22× | 作为 SGLang 没有 custom_mask 后端时的替代（prefill 走 FlexAttention）；需要形状分桶/填充以便 graph |
| VisionZip（gapfill） | arXiv:2412.04467 | ViT attention 选 dominant token + 相似度合并，视觉 token 砍到 ~10% | prefill 8× 降低、11 benchmark ~95% 性能 | training-free、正交；Qwen3-VL 的 ViT 不是 CLIP，dominant 判据需重校准；密集文字图风险 |
| RedVTP | arXiv:2511.12428（CVPR 2026） | 用 dLLM 的 masked response token 对 visual token 的 attention 估重要性，一次推理后固定分数、跨步不重估，剪低分 token | LLaDA-V +186% 吞吐、LaViDa +28%，延迟最多降 65%，精度不降 | dLLM 专用、training-free；保留率需在我们的 checkpoint 上扫 |
| dLLM-Cache（prompt 侧） | arXiv:2506.06295（ICML 2026） | prompt KV 整段复用/周期刷新，response 按跨步相似度部分更新 | HotpotQA 9.1× FLOPs 降低 | 省的是"每步重复读 prompt"，不是首次 prefill 的 2032 步；可叠加 |

### 2.2 P2 —— 每步开销与 CUDA graph

| 方法 | 来源 | 机制 | 宣称收益 | 适用性 / 风险 |
|---|---|---|---|---|
| SGLang #18810 融合 kernel | sgl-project/sglang PR | softmax/argmax/threshold/fallback 融合进一个 Triton kernel，on-device atomic 计数去 `.item()`，去噪循环无数据相关主机控制流 → 可 graph 捕获 | kernel 1.20→0.13 ms（9.3×）；H20 bs=1 +4.6%，高并发 +7.5% | 与本机 dLLM graph runner 直接互补；**最优先的引擎改动** |
| Fast-dVLM（公开先例） | arXiv:2604.06832 | 双向起草整块 + 因果校验、接受最长匹配前缀并裁剪 paged KV，每块 2 次静态形状 forward；在 SGLang 扩展 scheduler 支持双向/因果交替并启用 CUDA graph | 仅接入 SGLang：112.7→319.0 TPS（5.63× vs AR 56.7） | 训练侧是转换 VLM 的 SFT；但"两阶段静态 forward + graph"的引擎思路可脱离其权重单独借用；与我们的 `SGLANG_OP_CAUSAL` 开关同构 |
| CUDA 条件图节点（gapfill） | NVIDIA blog（CUDA 12.4 / 12.8） | IF/WHILE/ELSE/SWITCH 节点，condition 由 device kernel 写 `cudaGraphSetConditional`，data-dependent 循环整张图捕获、零 host 往返；body 可原地改写 step-varying buffer | 免重捕获、消每步 launch/同步 | 能绕开我们"capture 成功但 replay 崩"的根因（每步换 buffer 语义）；需手写 CUDA graph，不能直接用 `torch.cuda.graph` |
| Sillage | arXiv:2612.10463 | 整个去噪步（含 commit）进一张 graph；slot 常驻 device、每请求 block cursor 异步推进，host 每步只一次两标量 D2H；按行数分档最多 8 图 + frozen rows + freeze-aware compaction | 2–4×（batch 128–512，compute-bound） | **batch=1 反而更慢（1.1–2.0×）**；可移植的是"整步进图 + 单一 D2H"的设计，不是数字 |
| Mirage Persistent Kernel（gapfill） | arXiv:2512.22219 | compiler+runtime 把整段推理 mega-kernelize，kernel 内设备端调度，跨 kernel 无 host 同步 | 端到端最多 1.7× | 研究级，改造量大；若 31 vs 16 ms 主要来自 launch/调度才有意义 |
| Fast-dLLM DualCache | arXiv:2505.22618 | 干净前缀 KV 只算一次；块窗口外全 MASK 远后缀也缓存，每完成一块刷新；块内只重算当前块 | 27.6×（LLaDA 8-shot/1024）；GSM8K-256 8.1× | block=8/4 的可省比例远小于 block=32；属生成阶段收益 |
| FlashBlock | arXiv:2602.05305 | 块外 token 对 attention 输出的贡献跨步几乎不变，缓存"块外注意力输出"，每步只重算块内 | 1.44× 吞吐、注意力时间 -1.6× | 专为 block diffusion；需能拆分块内/块外贡献的 kernel |
| Elastic-Cache | arXiv:2510.14973（ICLR 2026） | attention drift 决定何时刷新、KV 动态随深度决定刷新范围（只重算深层）；远 MASK 按 block 整体缓存 | 8.7×@256、长序列 45.1×；LLaDA-V 上实测 | 与 block 结构天然吻合；属每步重算优化，不解决首次 prefill |
| Sparse-dLLM / dKV-Cache | arXiv:2508.02558（AAAI 2026）；arXiv:2505.15781（NeurIPS 2025） | 动态 cache 驱逐 + 稀疏注意力；按 token 稳定度延迟写缓存 | 10×；2–10× | dKV-Cache README 明说 **batch=1 收益不显著甚至更慢**；我们的退化分布让"稳定 token"更少，期望要保守 |
| 确定性 kernel（反向用途） | Thinking Machines blog；arXiv:2511.17826；LMSYS 博客 | batch-invariant 归约顺序，使 padding/batch 不影响结果 → graph padding 不再改变 logits | 1000 次采样 80 种→1 种；代价 ~34–61% | 不是为了快，是为了让 graph 安全/可复现；可与 P5 共用 |

### 2.3 P3 —— 提交率（flat 分布下的核心）

| 方法 | 来源 | 机制 | 宣称收益 | 适用性 / 风险 |
|---|---|---|---|---|
| 静态配额 top-k（LLaDA 官方策略） | LLaDA `generate.py`（arXiv:2502.09992） | 每步固定提交 `k=⌊masked/steps⌋`（余数前移）个最高置信位置；`steps<block_length` 时 k≥2；置信度整体偏低也强制前进 | 论文无加速数字；机制上保证任意分布下都有 k 个提交 | **最适合先试**：OpenPangu 几乎 1 token/步，配额法可直接把 TPF 抬到 ≥2；实现只在 `low_confidence.py` 加一个模式 |
| OSDT 动态阈值 | arXiv:2511.02077 | 置信度跨 block/step 强波动但同数据集轨迹相似：一条序列校准出 block/step 级阈值表，后续输入复用 | +24%~50% tok/s | 适配器级、零额外开销；对退化 checkpoint 需确认轨迹仍相似 |
| DUS / Plan for Speed | arXiv:2506.19037（ICML 2026） | 把位置分到互不相邻的 dilated 组、每组并行 unmask，最小化 joint entropy 上界；解释"置信度法在 flat 分布下退化为近 AR" | 最高 5.8× wall-clock | 推理-only、planner-free、B 为确定性速度旋钮；可与 adaptive sampler 叠加 |
| KLASS | NeurIPS 2025 | 相邻两步同位置分布 KL<ε 且 confidence>τ 才提交；正确预测的 KL 系统性更低，是与绝对置信度正交的第二信号 | 最高 ~2.78× | 需引擎保留上一步完整分布；对"低置信但稳定"的退化 checkpoint 正好对症 |
| CreditDecoding | arXiv:2510.06133 | Trace credit 累积每位置历史 logits，与当前 logits 融合抬高"正确但低置信"token 的分数再按阈值提交 | 最高 5.48×，+0.48 acc | 退化模型上可能放大重复模式，需配 repetition penalty |
| S2D2 | arXiv:2603.25702 | block size=1 退化 AR ⇒ 同一模型当 verifier：块并行起草 + 逐 token AR 验证，轻量 routing 决定何时验证值得 | 相对调优 dynamic +1.57×、+4.5 点；相对 static 4.4× | training-free；验证开销在 block=4 时占比更高，需实测 |
| Fast-dLLM factor / Fréchet profile | arXiv:2505.22618；arXiv:2606.02955 | 用 product-of-marginals 质量界定提交集合大小；Fréchet 版按排序后的完整置信度剖面选集合（异构置信度推广），等置信度时严格退化回原规则 | factor +40–50%；Fréchet 同精度 +37% | 纯 drop-in 替换现有选择器；我们的退化分布正是"置信度不均"场景 |
| MBD-LM MultiTF | arXiv:2606.29215 | 对现有 block checkpoint 后训练"同时解一串 block"（noise-group teacher forcing + 随机 noise scheduler），配静态形状 Block Buffer 解码 | TPF 3.47→6.19 且精度 79.95→81.03；+DMax 9.34（-1.02%） | **后训练即可**，不必从零训练；OpenPangu block=4 可"不改块、同时推多个块" |
| DMax | arXiv:2604.08302 | 软并行解码（mask embedding→token embedding 渐进细化）+ On-Policy Uniform Training 学会从自身错误恢复 | GSM8K TPF 2.04→5.47、MBPP 2.71→5.86，精度保持 | post-training；与 MBD 叠加已见 9.34 TPF |
| dUltra | arXiv:2512.21446 | RL（GRPO）训练 unmasking planner head，Bernoulli 提交概率；reward=可验证+蒸馏+步数 | 优于 Fast-dLLM/d3LLM/dParallel（无 TPF 数字） | 需 RL finetune + 新 head，成本最高 |
| APD | arXiv:2506.00413 | 小 AR 模型与 dLLM marginal 乘性混合，speculative 接受/拒绝，并行 token 数自适应 | >5 token/iter、精度接近 1 token/iter | 需外接小 AR 模型；与"反向投机"缺口（G5）同族 |
| ReMDM / T2M（质量侧） | arXiv:2503.00307（NeurIPS 2025）；arXiv:2604.18738 | 允许 remask 已解码 token 重采样；T2M 把可疑 token 重置为 [MASK]（而非替换）在 in-distribution 上下文重预测 | 质量提升（T2M 修复 last-mile 错误的 41.3%） | 会增加步数；建议只对低置信块触发，作为提交率提高后的质量保险 |

### 2.4 P4 —— block size（训练侧）

| 方法 | 来源 | 机制 | 收益 / 条件 |
|---|---|---|---|
| DiffusionVL 论文本身 | arXiv:2512.15713（plausible） | block=8 已是质量/并行折中：block 1→16，ChartQA 82.8→77.4、MMMU-Pro 32.1→31.0 | 佐证"调大 block 会掉点"，需训练侧解决 |
| Fast-dLLM v2 | arXiv:2509.26328 | block=32 + sub-block=8 的层级结构；互补掩码；~1B token SFT 转换 Qwen2.5 | 2.54× vs AR（A100）；block 不一致掉点（62.0→58.5） |
| Fast-dVLM | arXiv:2604.06832 | block size 2→32 课程退火 + 转换 SFT；不做退火 block 32 平均 -4.4%、MMMU-Pro-V -32.5% | VLM 转换先例；需重训 |
| BARD | arXiv:2604.16514v5 | 从 AR VLM 先适配 B=4 锚点，再按 (4,8,16,32) 逐级合并相邻 block、每级从冻结 B=4 蒸馏；混合噪声调度让模型能改写可见错误 | ~3× 解码吞吐、多数 benchmark 不降；**B=4 锚点与 OpenPangu 完全同构**；成本 1M–4.4M 样本 |
| T* / DreamReasoner | arXiv:2601.11214；arXiv:2606.19257 | 课程式 RL/训练从小 block 逐步放大；DreamReasoner 显示大 block 训练破坏长 CoT，课程后可用 | 定性；8B 推理模型可与 Qwen3-8B 竞争 |
| CDLM | arXiv:2511.19269（MLSys 2026） | consistency modeling 一次 finalize 多 token + 强制 block-wise causal mask 兼容 KV cache | 3.6–14.5× 延迟降低；需 finetune |
| D2F | arXiv:2508.09192（ICLR 2026） | discrete diffusion forcing：允许多 block 未完成时预测后续（inter-block 并行），asymmetric distillation 改造预训练 dLLM | >2.5× vs 同尺寸 AR、>50× vs vanilla dLLM |
| MBD-LM（同 2.3） | arXiv:2606.29215 | 不改 block size、同时推多个 block 的 post-training | TPF 3.47→6.19/9.34；对 block=4 最现实 |

### 2.5 P5 —— 数值 parity

| 方法 | 来源 | 机制 | 结论 |
|---|---|---|---|
| batch-invariant kernels | Thinking Machines blog + `batch_invariant_ops` | 固定每个元素的归约顺序；attention 在 kernel 前更新 KV/page table，使 prefill/decode/chunked/prefix 看到相同布局 | 同 prompt 1000 次从 80 种输出→1 种；代价 matmul ~20%、e2e ~1.6× |
| 非确定性来源量化 | arXiv:2506.09501（NeurIPS 2025） | batch/GPU 数/TP/dtype 改变归约顺序，近并列 argmax 翻转；LayerCast（16-bit 存储、FP32 计算） | bf16 greedy 下准确率波动可达 9%、回答长度差 9000 token |
| SGLang 确定性模式 | LMSYS 博客；本机 `enable_deterministic_inference` | batch-invariant kernel + 固定 split-KV；与 CUDA graph/radix cache 兼容 | 50 次重复 1–18 种→1 种；~34.35% 减速；graph 回收 ≥2.79×（博文的 TP 泛化表述被核验降为 plausible） |
| kernel 选择的实证 | PyTorch CUDA-free 博客（plausible） | 同一模型换 Triton attention 实现，部分 kernel 直接输出不连贯文本 | 支撑"Triton vs SDPA 翻转 argmax 不是实现 bug"；parity 需固定后端 |
| T2M / Remask | arXiv:2604.18738 | 语义层的"纠正"：并行步内互相矛盾的 token 重置为 mask 重预测 | 质量保险，不解决数值 parity |

## 3. 落地路线图（对应到本仓库）

### 3.1 第 0 步：先确认本机 SGLang 的 dLLM 能力边界（半天）

- 读 `sglang/srt/dllm/mixin/scheduler.py`：prefill 请求返回 `ForwardMode.DLLM_EXTEND`；确认当前
  build 的 DLLM_EXTEND prefill 是否已覆盖多个 block（日志 grep `DLLM_EXTEND`、观察 prefill batch 的
  `#new-token` 是否 > block_size）。
- `decode_cuda_graph_runner.py` 已支持在 graph 下跑 DLLM_EXTEND；我们此前崩溃是在**未启用
  `capture_input_preparation` 的 LowConfidence** 上开 graph。用 `SGLANG_OP_CAUSAL` 之外的路径做
  A/B：仅去掉 `--disable-decode-cuda-graph`、其余不动，确认崩溃点仍是 `top1_mask`；
  然后按 3.3 改算法。
- 检查 `srt/dllm/attention.py` 的 FA4/dllm_varlen 路径对 `--attention-backend triton` 的依赖，
  以及 FLASH_ATTN/FA4 下是否默认走它。

### 3.2 第 1 步：提交策略（天级，收益最大且无引擎风险）

落点：`sglang_adapter/` 新增算法配置 + `srt/dllm/algorithm/low_confidence.py` 的最小补丁。

1. **静态配额模式**（LLaDA 式）：`k=max(1, masked//steps_left)`，按置信度 top-k 提交；
   解决 OpenPangu 的 1 token/步，预计 TPF 1→2（block=4 时接近 Qwen 的 2.5）。
2. **动态阈值表（OSDT）**：对每类提示校准一次 block/step 阈值，替换固定 0.9。
3. **KL 稳定性判据（KLASS）或 trace credit（CreditDecoding）**：给"低置信但跨步稳定"的位置
   额外放行；对退化 checkpoint 先做温度缩放/ margin 校准（补查 G6），并加 repetition penalty。

预期：Qwen3-VL 256 token 从 125.6 tok/s 提升到 170–250 tok/s（保守按 +37%~+50% 记）；
OpenPangu 从 38.3 tok/s 提升到 60–90 tok/s。用现有 `bench.py sglang` + `--ignore_eos`
和 `probe_logits.py` 的 exact-match 回归验证质量。

### 3.3 第 2 步：graph 化与融合 kernel（周级）

两条可选路径，优先做 (a)：

- (a) **移植上游 #18810 思路**：把 softmax/argmax/threshold/fallback 融进一个 Triton kernel，
  去掉每块 `.item()`；必要时开启 `capture_input_preparation`（参照 `gemma4_renoise.py` 的类属性与
  `use_graph_input_preparation` 用法）。目标：31 ms → ~16 ms/前向，OpenPangu 256 token 的
  ×0.59 至少回到 ~×1。
- (b) **条件图节点（CUDA 12.4+）**：用 IF/WHILE 捕获"直到全部 commit"的循环，condition 由 device
  kernel 写；改造量大，但根治 step-varying buffer 的 replay 崩溃。

### 3.4 第 3 步：multi-block prefill（周级，P1 的根治）

- 首选 **FlashInfer `custom_mask`**（本机已有）：把 prompt 的 block-causal 掩码码成 bit-packed
  位图，一次 forward 覆盖 8–16 个 block；只对最后一个 block 物化 lm_head。
- 若本机 DLLM_EXTEND 已带 block-causal extend（第 0 步确认），则只需在 dLLM prefill 调度里把
  chunk 从 block_size 放大到 2K–16K（LMSYS 博客模板）。
- 预期：benchmark.png 16k 冷启动 72 s → 个位数秒；掩码计算与暂存（~2 MB）可忽略。

### 3.5 第 4 步：视觉 token 预算（天级，正交）

- 处理器侧暴露 `max_pixels`/token 预算；先扫 benchmark.png 的 198×16 exact-match 是否保持，
  再考虑 VisionZip 式合并或 RedVTP 的 attention 分数剪枝。
- 16k → 4k 视觉 token 可把 P1 的 2032 块降到 ~500 块，即使不改引擎也是 ~4× 收益。

### 3.6 第 5 步：后训练（可选，周–月级）

- **MBD MultiTF + DMax** 在现有 Qwen3-VL / OpenPangu checkpoint 上 post-train：TPF 3.47→6+ 的先例，
  是 block=8 最现实的"提交率"路线（不改 block）。
- OpenPangu 想放大 block：**BARD 的 B=4 锚点 → (8,16,32) 合并蒸馏**与我们的起点同构；
  Fast-dLLM v2/Fast-dVLM 提供课程退火的工程细节。
- 若要一步采样多 token：CDLM（consistency）与 D2F（diffusion forcing）是两条已发表的 finetune 路线。

### 3.7 第 6 步：质量与 parity 规范

- 回归集固定：`probe_logits.py` 的 causal top-3 必须逐位一致（这是权重/MRoPE 正确的硬约束）；
  block 路径用 top-1/top-2 一致率 + KL 衡量，不再要求逐 token 相等。
- 需要 bit-parity 时开 `enable_deterministic_inference`（~34% 减速），只用于离线对照。
- 提交率提高后，用 T2M 的 remask 修复 last-mile 错误，防止并行步互相矛盾的 token 累积。

## 4. 风险与预期管理

- **论文条件与我们的差异**：绝大多数加速数字来自 LLaDA/Dream 全序列掩码、block=32、文本任务、
  batch≥32；dKV-Cache 与 Sillage 都明确说 batch=1 收益有限。我们在 batch=1、block=8/4、VLM 上
  应按"论文倍数 × 0.3–0.5"设预期。
- **退化 checkpoint**：绝对置信度不可信 → 优先用配额/稳定性/信用/学习型提交，而不是继续调阈值；
  任何提交率提升都要先过一个质量门槛（我们已有 exact-match 与 top-k 对拍工具）。
- **视觉剪枝**：密集文字/表格图像是 OCR 敏感区；以 benchmark.png 的 198×16 作为硬回归。
- **数字来源**：2026 年的 Fast-dVLM、Sillage、Mirage 等多为作者/厂商自报，未见独立复现；
  引用时保留其自报口径。

## 5. 附录：51 条候选与核验状态

46 条检索结果 + 5 条缺口补查。核验：42 confirmed / 4 plausible（DiffusionVL、TML 博客、SGLang 确定性
博客、PyTorch 博客——偏差已在其条目内注明）；补查条目为文档/仓库级证据，未走对抗核验。

| # | 标题 | 来源 | 问题 | 成本 | 核验 |
|---|---|---|---|---|---|
| 1 | Fast-dLLM（DualCache） | arXiv:2505.22618 | P2,P3 | engine-patch | confirmed |
| 2 | Fast-dVLM | arXiv:2604.06832 | P2,P3,P4 | training | confirmed |
| 3 | Fast-dLLM v2 | arXiv:2509.26328 | P2,P4 | training | confirmed |
| 4 | Elastic-Cache | arXiv:2510.14973（ICLR 2026） | P1,P2 | engine-patch | confirmed |
| 5 | FlashBlock | arXiv:2602.05305 | P2 | engine-patch | confirmed |
| 6 | dLLM-Cache | arXiv:2506.06295（ICML 2026） | P1,P2 | engine-patch | confirmed |
| 7 | Sparse-dLLM | arXiv:2508.02558（AAAI 2026） | P2 | engine-patch | confirmed |
| 8 | dKV-Cache | arXiv:2505.15781（NeurIPS 2025） | P2 | engine-patch | confirmed |
| 9 | Fast-dLLM（提交机制） | arXiv:2505.22618 | P3 | config | confirmed |
| 10 | Fast-dLLM++ Fréchet profile | arXiv:2606.02955 | P3 | engine-patch | confirmed |
| 11 | OSDT 动态阈值 | arXiv:2511.02077 | P3 | adapter | confirmed |
| 12 | S2D2 自投机 | arXiv:2603.25702 | P3 | engine-patch | confirmed |
| 13 | LLaDA（配额提交） | arXiv:2502.09992 | P3 | engine-patch | confirmed |
| 14 | Block Diffusion (BD3-LM) | arXiv:2503.09573（ICLR 2025 Oral） | P3,P4 | config | confirmed |
| 15 | ReMDM | arXiv:2503.00307（NeurIPS 2025） | P3 | engine-patch | confirmed |
| 16 | APD | arXiv:2506.00413 | P3 | engine-patch | confirmed |
| 17 | SGLang roadmap #14199 / PR #14203 #18810 | GitHub | P1,P2,P3 | engine-patch | confirmed |
| 18 | LMSYS LLaDA 2.0 博客 | lmsys.org | P1 | engine-patch | confirmed |
| 19 | vLLM DiffusionGemma | vllm.ai blog | P1,P2 | engine-patch | confirmed |
| 20 | FlexAttention / FlashMask | arXiv:2412.05496；2410.01359 | P1 | adapter | confirmed |
| 21 | Multi-Block Diffusion (MBD) | arXiv:2606.29215 | P3,P4,P2 | training | confirmed |
| 22 | dInfer | arXiv:2510.08666 | other,P2,P3 | engine-patch | confirmed |
| 23 | Sillage | arXiv:2612.10463 | P2,P3 | engine-patch | confirmed |
| 24 | RedVTP | arXiv:2511.12428（CVPR 2026） | P1 | adapter | confirmed |
| 25 | BARD | arXiv:2604.16514 | P4,P3 | training | confirmed |
| 26 | DiffusionVL | arXiv:2512.15713 | P3,P4 | training | plausible |
| 27 | batch-invariant kernels（TML） | thinkingmachines.ai | P5,other | engine-patch | confirmed |
| 28 | LLaDA-V | arXiv:2505.16933（CVPR 2026） | P1,P2 | training | confirmed |
| 29 | Dream-VL/VLA | arXiv:2512.22615 | other | training | confirmed |
| 30 | DMax | arXiv:2604.08302 | P3 | training | confirmed |
| 31 | dUltra | arXiv:2512.21446 | P3 | training | confirmed |
| 32 | DUS（Plan for Speed） | arXiv:2506.19037（ICML 2026） | P3 | engine-patch | confirmed |
| 33 | D2F | arXiv:2508.09192（ICLR 2026） | P3,P4 | training | confirmed |
| 34 | T* | arXiv:2601.11214 | P4 | training | confirmed |
| 35 | DreamReasoner 课程 | arXiv:2606.19257 | P4 | training | confirmed |
| 36 | CDLM | arXiv:2511.19269（MLSys 2026） | P3 | training | confirmed |
| 37 | 非确定性量化 | arXiv:2506.09501（NeurIPS 2025） | P5,P2 | engine-patch | confirmed |
| 38 | SGLang 确定性博客 | lmsys.org | P5,P2 | config | plausible |
| 39 | PyTorch CUDA-free 博客 | pytorch.org | P5 | config | plausible |
| 40 | T2M（Remask, Don't Replace） | arXiv:2604.18738 | P5,P3 | adapter | confirmed |
| 41 | KLASS | NeurIPS 2025 | P3,P5 | adapter | confirmed |
| 42 | CreditDecoding | arXiv:2510.06133 | P3,P5 | adapter | confirmed |
| 43 | FlashInfer `custom_mask`（补查） | FlashInfer 文档 | P1 | engine-patch | 文档级 |
| 44 | CUDA 条件图节点（补查） | NVIDIA blog | P2 | engine-patch | 文档级 |
| 45 | Mirage MPK（补查） | arXiv:2512.22219 | P2 | research | 文档级 |
| 46 | AdaBlock-dLLM（补查） | arXiv:2509.26432 | P4,P3 | adapter | 文档级 |
| 47 | VisionZip（补查） | arXiv:2412.04467 | P1 | adapter | 文档级 |

（表中同族条目在本机检索结果里有重复出现，已按要求去重；去重前 48 条、去重后 46 条，附录按主题
合并了少数重复行，共 47 行。）
