# OpenPangu：先筛位置，再投影到词表（离线实验）

依赖上级 `burst` 和其父目录的 SGLang 1.0.1 DiffusionVL 补丁。只针对单 GPU、BF16、Triton、FDFO、固定 8 位、threshold、`confirm_fuse: false` 的 OpenPangu 离线评测。**默认关闭，不用于在线服务、Qwen、TP、量化或带额外 logit 处理的模型。** 未改模型权重、共享 site-packages 或原 YAML。

## 构建与校验

在 dvlm_med_h200 上按 `~/AR2Diffusion-handoff.md` 加载 `paths.sh` 后：

```bash
h="$D/sglang_adapter/sg101/burst/openpangu_head"
out="$W/op_check_$(date +%s)"
bash "$h/check.sh" "$S" "$out"
```

`build.py` 从 `manifest.json` 校验输入、补丁和产物摘要，要求目标不存在。`op/` 是私有模型适配器；`lib_head/` 和 `lib_pack/` 二选一。未替换的 SGLang 文件可能是符号链接，禁止在产物内就地改源码。CPU 模拟覆盖九步 216 批、动态压缩 432 批，含确认 KV、部分提示、重排和异常边界；不替代真实模型精度回归。

## 做了什么

`op.patch` 令解码图返回隐藏状态，图外复用原 LM head，保留词表边界屏蔽和 FP32 选词。不是裁词表：每个保留位置仍投影到全部有效词。禁止单独启用模型覆盖。仅在子进程设置 `PYTHONPATH=$out/op:$out/lib_pack:$D:…`，同时启用 `DVLM_OP_HEAD9=1 DVLM_OP_PACK=1`；实际参数以配套 `sg.sh` 为准。

- `lib_pack.patch`：每个请求携带上一轮已回读 token 中的剩余 mask 数上界。第 i 步（从 0 起）使用 `sum(max(count-i,0))`，向上补到 32、最多为批内实际位置数；在 GPU 上收集未完成位置，投影后按原位置散回，保留阈值、兜底选最大值及平局次序。不逐步为长度做主机同步。最后必须有一次读入完整 token 的前向才能提交 KV。全批只需确认时跳过投影；预算不足或新生成 mask 报错。`OP_PACK` 记录阈值、投影位置、原位置（不含 CUDA Graph 补行）。CPU 覆盖 2/3/6/9 步，实验脚本仅放行 2/3 步。
- `lib_head.patch`：九步专用对照，仅用 `DVLM_OP_HEAD9=1` 配 `lib_head`，不设 `DVLM_OP_PACK`。每行从 8 个位置依次递减到 1，最后仅确认 KV，投影 36/72 个位置。适用于 0.9/1.0；不解决九步内过早完成导致的重复主干计算。

改变矩阵形状、调度次序可能改变 BF16 结果。降阈值到 0.8 是**额外的解码策略变化**，不可把总收益归因于分支实现。位置数降低也不等于整个模型耗时同比例降低。

## 复现

本机评测封装位于 `$W/ophead_20261224_Wr9PME/replay.sh`。`bash replay.sh prepare` 在新目录重建、核验固定题单和覆盖、跑 CPU 测试，不占 GPU；确认 GPU 6 空闲后 `bash replay.sh run` 从新目录依次跑同卡 HF、0.9 三步原版/压缩、0.8 两步原版/压缩及压缩重复。每轮检查 UUID、锁、显存、端口和外部进程。若触发保护立即检查新目录的日志，不要覆盖历史数据。判分/配对见 `RESULTS.md`、`AUDIT.md`，完整启动耗时见 `COLD.md`，投影计数见 `COST.md`。结论见 `$W/opburst_20261224_WrnYyR/FINDINGS.md`。
