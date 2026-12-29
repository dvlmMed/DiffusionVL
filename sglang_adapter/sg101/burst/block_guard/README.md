# 实验性完整块保护：FDFO 非融合解码

仅用于已打 DiffusionVL sg101 补丁的 SGLang 1.0.1，与上级 burst 一起生成独立覆盖，不会改共享安装。测试路径为 OpenPangu、BF16、8 token、3 步、无延后、384 并发、静态比例 0.68。未启用 confirm-fuse 或独立上下文编码。

## 现象与边界

在旧 `_get_dllm_remain_tokens` 非按需求计价的路径中，普通解码先将长度限制为一个块，但当剩余预算非正，后续逻辑会重新使用整轮 `rem_dllm_tokens`，可能超过块宽。小于一块的正余量也可能造成短窗口。本次原日志出现 384 行合计 3093 个 token（正常解码应为 3072），下一次复用 KV 时 `fresh_slots` 为 None，调度器退出。未直接改分配器、伪造 KV 或跳过题目。

`guard.patch` 只约束这一条非融合 FDFO 解码分支：正余量不足一块则推迟；原来允许非正预算回退时，计算预算足够则最多取一整块。照旧由原分配器执行实际内存检查。非 FDFO、预填充、融合、独立上下文和按需求定价不变。对每个触发保护的 adder 至多记录一行 `DVLM_BLOCK_GUARD`。**不保证通用低显存服务可进展**：尤其低于一块、已无可运行请求的极端场景仍需单独调度验证。勿直接改生产默认。

## 复现

`S` 指安装目录 `site-packages/sglang`，`kit` 指本目录；在新的工作目录中执行：

```bash
export S
python3 -B "$kit/build.py" "$S" lib_guarded
python3 -B "$kit/test_guard.py"
```

测试抽取真实预算计算函数，覆盖预算正负、剩余 1 到 7、整块边界、预填充 / 解码、FDFO、融合及按需求计价的分流，共 2016 种组合和一个模拟 384 行尾部用例。不是完整调度模拟。使用时仅为独立测试进程设置 `PYTHONPATH="$PWD/lib_guarded:$D"`；退出进程、去掉路径即回退。
