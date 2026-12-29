# SGLang 1.0.1 / DiffusionVL 固定宽度 Graph 评测

这是可选路径，不替换线上默认配置。`w8` 是每次解码 8 个位置，不是 8 bit 量化。服务使用 BF16、Triton、单卡；Qwen 为 threshold=1.0、canvas=2048，OpenPangu 为 0.9、1024。均禁用 confirm-fuse 以消除混合解码宽度。预填充仍为 eager。输出可能随 batch 构成变化；不能保证逐 token 相同。

## 引擎重放

在 DiffusionVL 根目录操作。`manifest.json` 记录 cp311 Linux wheel、补丁及每个目标的 SHA256。原 wheel 共 6038 个 Python 文件，11 改 1 增。脚本只生成私有覆盖目录，不改安装。覆盖目录依赖原安装，不能单独搬运。仅在激活已装完整依赖的对应版本后使用。若提示 Already patched 不要设置空的覆盖目录。

```bash
kit=$PWD/sglang_adapter/sg101
python3 "$kit/overlay.py" "$S" "$WORK/sg101-overlay"
# 只在上一步提示 Prepend to PYTHONPATH 时执行
export PYTHONPATH="$WORK/sg101-overlay${PYTHONPATH:+:$PYTHONPATH}"
```

这里 `$S` 为 `site-packages/sglang`，`$WORK` 为当前用户的私有实验目录，`$V` 为服务虚拟环境。当前服务器的安装已经打补丁。引擎补丁不含另测的 LowConfidence 混宽实验。需要恢复时移除覆盖路径并重启自有服务即可。

## 启动

先检查空闲卡、端口。按模型选下面的一条命令，权重为 SGLang 可加载目录，不是原始训练目录。服务绑定 127.0.0.1。可调 slots，下面 96 是实验值；启动日志应显示实际 max_running_requests 和解码阶段 cuda graph: True。

```bash
export DIFFUSIONVL_SGLANG_VENV="$V"
CUDA_VISIBLE_DEVICES="$GPU" bash sglang_adapter/run_eval_graph.sh qwen "$Q/ckpt_view" "$PORT" 96
CUDA_VISIBLE_DEVICES="$GPU" bash sglang_adapter/run_eval_graph.sh openpangu "$R/data/dvlm/ckpt/OpenPanguVL-combined224k-ep3-sgl" "$PORT" 96
```

## 流水客户端（可选）

仅适用客户端和服务能读取同一临时路径的场景。将原 MedEvalKit 客户端复制到新目录，先核对原文件 SHA256 为 `d6447a7d72e8a1b31fdf44fc4f0d938208925e459ad5ac3dcd1c18405a29d3a9`。PNG 仍为无损，压缩等级 1。主线程负责图片读取和模板构造，工作线程写图并请求，保留输出顺序，HTTP 重试结束后释放各自 PNG。请求到达顺序会变化。

```bash
mkdir -m700 "$WORK/client" && cp "$A/diffusionvl_sglang_adapter.py" "$WORK/client/"
patch -d "$WORK/client" -p1 --batch --fuzz=0 < "$kit/stream.patch"
export PYTHONPATH="$WORK/client:$A${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR=$(mktemp -d /tmp/dvlm_client.XXXXXXXX)
export SGLANG_EVAL_URLS="http://127.0.0.1:$PORT" SGLANG_EVAL_CONCURRENCY=96 EVAL_BATCH_SIZE=512
```

`$A` 指向 MedEvalKit 的 `dvlm-parallel-eval/scripts/sglang`。检查实际导入文件，避免脚本目录优先级覆盖。客户端使用各自的 HF processor、min/max_pixels=147456/1048576、temperature=0、正常 EOS、max_new_tokens=1024。完整对照应分别报告相同卡数的批处理时间和包含启动、加载、评分、停服的总耗时。单集、短 probe、合计分数均不足以证明逐题无损。
