# 固定宽度块内图重放与视觉分段（实验）

仅在本机 sg101 单卡 BF16、Triton、W8、FDFO、无融合的离线实验中使用。加载 paths.sh 后 `cd "$W/tick_20261224_g8PrZ3"; bash replay.sh prepare` 可在独立目录重建和 CPU 校验。详见 FINDINGS.md、PROFILE.md、AUDIT.md、COLD.md。不要写入指向共享安装的符号链接。

- profile_burst.py：已有回读后统计 CUDA 事件。墙钟与 GPU 区间有重叠。
- build.py + tick.py：DVLM_TICK=1 配对启用私有 runner 和算法。选词、mask 更新、静态 ID 写回、前向前完成判定入图。保留提示、最终 KV 确认，屏蔽填充行。块内复用注意力元数据，不跨块推进或接管 EOS，不接压缩头。
- build_vision.py + vision.py：分图片与窗口 varlen 注意力，可能有数值差异。combined.py 叠加既有投影压缩。coalesce.py 将新预填充合批门槛改为 8，最多等 2 轮，不是多流重叠。
- 已验证 CPU 360 批 tick、30 个视觉模型用例与 4 个异常布局、432 批压缩及 3300 项调度；三个 GPU 视觉用例最大绝对差 0.00390625。仅在确认 GPU 6 空闲且无队列时运行 replay.sh run。本轮逐组运行，封装只测试了 prepare。
