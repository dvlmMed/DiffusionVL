"""Run a Python script with this process's CUDA allocator capped.

Use it to share a GPU with someone else's job: past the cap *this* process gets the
OOM, so it can never grow into memory the neighbour needs.

Single-GPU job (inference, one eval worker):
    GPU_MEM_CAP_GB=40 python run_capped.py <script.py> [script args...]

Multi-GPU training (one process per rank, rank = LOCAL_RANK): pass the launcher an
entry that is this file, and name the real entry in CAPPED_ENTRY. With the OpenPangu
training script that is
    TRAIN_ENTRY=<this file> CAPPED_ENTRY=<repo>/train/llava/train/train_mem.py \
    GPU_MEM_CAP_GB=72 bash train/scripts/diffusionvl_openpanguvl_finetune_dvlm_distill_20k.sh ...
In that mode the script path comes from CAPPED_ENTRY and sys.argv[1:] are forwarded.
"""
import os
import runpy
import sys

import torch

cap_gb = float(os.environ["GPU_MEM_CAP_GB"])
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
torch.cuda.set_device(local_rank)
total = torch.cuda.get_device_properties(local_rank).total_memory
torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb * 1024**3 / total), local_rank)
print(f"[run_capped] rank{local_rank}: allocator capped at {cap_gb:.0f} GB of {total / 1024**3:.0f} GB",
      flush=True)

entry = os.environ.get("CAPPED_ENTRY")
if entry:                     # training: the launcher already put the script args in argv[1:]
    sys.argv = [entry] + sys.argv[1:]
else:                         # direct: argv[1] is the script to run
    entry = sys.argv[1]
    sys.argv = sys.argv[1:]
runpy.run_path(entry, run_name="__main__")
