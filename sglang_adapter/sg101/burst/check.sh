#!/bin/bash
# 在已装 sg101 补丁的环境上创建私有覆盖并执行 CPU 差分测试。
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo 'usage: bash check.sh /path/to/site-packages/sglang /new/test-dir';exit 2; }
kit=$(cd "$(dirname "$0")" && pwd)
source_dir=$(realpath "$1")
mkdir "$2"; cd "$2"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DVLM_FDFO_STEPS DVLM_PREFILL_WAIT DVLM_DEBUG_COMMIT
python "$kit/overlay.py" "$source_dir" "$PWD/lib"
test -f lib/sglang/srt/dllm/algorithm/low_confidence.py
ln -s "$source_dir/srt/dllm/algorithm/low_confidence.py" baseline.py
ln -s lib/sglang/srt/dllm/algorithm/low_confidence.py low_confidence.py
cp "$kit"/{check.py,test_real.py,test_policy.py} .
python check.py
python test_policy.py
PYTHONPATH="$PWD/lib${PYTHONPATH:+:$PYTHONPATH}" python test_real.py
