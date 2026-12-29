#!/bin/bash
set -euo pipefail
umask 077
kit=$(cd "$(dirname "$0")" && pwd)
root=$2
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 -B "$kit/build.py" "$1" "$root"
root=$(realpath "$root")
for variant in head pack;do
  PYTHONPATH="$root/lib_$variant:$root/op" "$V/bin/python" -B "$kit/test_$variant.py" "$root/lib_$variant" >"$root/test_$variant.log" 2>&1
  tail -n 1 "$root/test_$variant.log"
done
