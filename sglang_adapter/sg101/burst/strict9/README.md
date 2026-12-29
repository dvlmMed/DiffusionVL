# Strict9 和两个独立诊断（均非默认）

只在已应用 sg101 基础补丁的 SGLang 1.0.1 上测试。用原用户和同一环境，建立独立目录。不要向符号链接写入。没有任何共享 venv、权重、原 YAML 修改。目录中各 patch **不是顺序叠加**。

## 9 步严格单选

`build.py` 先调父目录 overlay.py 校验原文件并构建独立 burst，再校验 manifest 和 strict9.patch。仅在固定 8、FDFO、threshold=1.0、9 步、非融合普通块、`DVLM_STRICT9=1` 下生效。日志首次触发出现 STRICT9_ACTIVE。关闭独立变量就回到父目录 burst。生产环境不加载此覆盖。

```bash
f="$D/sglang_adapter/sg101/burst/strict9"
t=$(mktemp -d "$W/strict9_cpu_XXXXXX")
python3 -B "$f/build.py" "$S" "$t/lib"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$t/lib:$D" OMP_NUM_THREADS=1 "$V/bin/python" -B "$f/test_strict9.py" "$t/lib"
```

显式 pending 状态模拟 HF Ragged：FP32 softmax、并列低位置优先；就算预测值为 mask_id，该位置也已填入。最后四次只收集剩余上限个位置，保留位置顺序；每行只剩至多一个位置时跳过 softmax。第九次仍要执行前向写入最终 KV，跳过选词，同时回读并检查没有未决位置。本实现没有压缩模型前向的行数，也不节省 LM head；收集整词表有复制成本。确认时不给出未决的 token，异常直接终止。只验证当前 8-token 单块路径，不承诺所有模型、调度及抢占重入场景。

测试共 360 批 / 28224 行：对照 HF 规则逐步比对每次前向输入和最后 KV，含 FP32/BF16、平局、部分提示、全空/全满、字面和预测 mask、输入地址及四种回退；模型前向为受控模拟。旧实现 BF16 softmax 会有舍入差异，只有 FP32 且不预测字面 mask 时额外与旧路径逐步比较。真实 Qwen 实测 logits 为 FP32，GPU 6 上与普通九步逐题对错 1987/1987 相同，不代表全文相同。14.345 vs 14.342 题/s，不主张有增益。

## 诊断

- `round_norm.patch` 是对 DiffusionVL adapter 私有副本的残差 RMSNorm 舍入消融，手动打开 cast_x_before_out_mul，保留原融合 QK。73 处切换已由日志确认。RAD 212 vs HF 227，触发 3pp 回退保护，**不采用**。`all_norm.patch` 为从原版出发的替代方案草稿，加入非融合 QK；因保护条件没有上卡验证，勿用于推理。
- `repeat_meter.patch` 只作用于父目录 burst 生成的独立 overlay，用于比较 0.9 阈值两步、三步重复确认。利用已有打包回读，在一次调度里若第 i 步已经确认，则 i+1 步为重复；保留第一次确认。打印 REPEAT_FDFO 实际行数、步数、重复行步、完成块数。模拟测试 180 项；会增加每批日志和少量统计开销，不能与未插桩组直接归因。
- 原始实验：`$W/align_20261224_gNZlFz` 和 `$W/strict9_20261224_JftSEa`，各自独立同卡；见前一目录 README、RESULTS、AUDIT、COLD。回退仅需在新进程中去掉覆盖路径和实验变量。
