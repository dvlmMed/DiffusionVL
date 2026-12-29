# DiffusionVL 多步解码与小批预填充合并（实验选项）

依赖父目录的 SGLang 1.0.1 DiffusionVL 补丁，不适用于干净 wheel。`burst.patch` 仅更改 `low_confidence.py` 与 `scheduler.py`，不改权重、阈值或默认启动脚本。`manifest.json` 固定应用前后及补丁校验值。请使用单卡、BF16、Triton、固定块宽 8、FDFO、threshold 且关闭 confirm-fuse 的评测路径。不把实验路径载入共享服务。

## 两个独立开关

- `DVLM_FDFO_STEPS=1` 默认执行旧逻辑。2、3、4、6、9 表示在同一组 KV 位置内连续做指定次数的 forward 和选词，最后一次性回读 token 和完成标志；不跨块。只有 threshold、FDFO、固定 8 位、无额外算法状态、非调试且非融合的解码批可进入。多块 canvas 预填充和融合路径仍走原实现。`done` 根据当前 forward **开始时**的 mask 判定，刚填完的块不能提前发布，必须等待包含最终 token 的 KV 确认。在一轮中提前完成的行仍会重复确认，可能增加短回答延迟或浪费计算。每步仍调用 model_runner，并非将所有步捕获在一张 CUDA Graph 中。
- `DVLM_PREFILL_WAIT=0` 默认原调度；1–4 表示小于 4 个新预填充请求、至少 32 个已进入解码的请求时，最多延后这么多个调度回合。已有分块预填充不会被延后。每回合仍调度解码，不主动睡眠。延后按调度回合计，**不等于毫秒**。这只合并小批次，不是多 CUDA Stream 并行。多步解码与延后叠加可能影响首 token 延迟。

## 测试与使用

`$S` 为已打基础补丁的 `site-packages/sglang`，`$V` 为对应虚拟环境，`$D` 为 DiffusionVL 仓库。`out` 必须是不存在的新目录。不要向覆盖目录的符号链接写入文件。

```bash
kit="$D/sglang_adapter/sg101/burst"
out="$PWD/burst-test-$(date +%Y%m%d_%H%M%S)"
PATH="$V/bin:$PATH" PYTHONPATH="$D" bash "$kit/check.sh" "$S" "$out"
# 以下变量只传给独立评测进程，GPU/端口需另行确认空闲。
# PYTHONPATH="$out/lib:$D" DVLM_FDFO_STEPS=3 DVLM_PREFILL_WAIT=0 ...
```

`check.py` 在 CPU 对照原始选词实现，覆盖 BF16/FP32、完成行、并列、字面 mask、不同阈值等；`test_real.py` 导入真实 SGLang FDFO，forward 和 KV 写入为受控模拟；`test_policy.py` 对实际调度函数执行队列状态测试。均不替代 GPU 上的模型精度和性能回归。回退方法：新进程移除覆盖路径和两个变量即可。没有四集精度验收前不要替换默认配置。
