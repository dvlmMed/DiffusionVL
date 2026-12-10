#!/bin/bash
# Safety net for running next to someone else's job on shared GPUs.
#
# Usage: gpu_share_watchdog.sh <my_pgid> <log> <gpu_indices,comma-sep> <foreign_pid> [<foreign_pid> ...]
#
# Every 5 s it checks (a) free memory on the given GPUs and (b) that every foreign PID is
# still alive. If either fails it terminates ONLY the process group <my_pgid> (TERM, then
# KILL after 15 s) and exits non-zero. It never signals any other process.
#
# <my_pgid> must be the group of the job you started with `setsid`. Do not take it from
# `$!` or `ps -p $!` right after `setsid ... &`: setsid may fork, so read it with
#   ps -eo pid,pgid,cmd | grep <your launcher>
# MIN_FREE_MIB (default 14000) is the free-memory floor per GPU.
set -u
MY_PGID=$1; LOG=$2; GPUS=$3; shift 3
FOREIGN="$*"
MIN_FREE_MIB=${MIN_FREE_MIB:-14000}
[ -n "$FOREIGN" ] || { echo "need at least one foreign pid to watch" >&2; exit 2; }
# nvidia-smi indices follow PCI bus order, so match them with CUDA_DEVICE_ORDER=PCI_BUS_ID.
while kill -0 -- -"$MY_PGID" 2>/dev/null; do
  ts=$(date +%T); line=""
  while IFS=, read -r idx free used; do
    idx=${idx// /}; free=${free// MiB/}; free=${free// /}; used=${used// MiB/}
    case ",$GPUS," in *",$idx,"*) ;; *) continue;; esac
    line="$line $idx,${used// /}MiB"
    if [ "$free" -lt "$MIN_FREE_MIB" ]; then
      echo "$ts WATCHDOG: GPU $idx free=${free}MiB < ${MIN_FREE_MIB}; stopping pgid $MY_PGID" | tee -a "$LOG"
      kill -TERM -- -"$MY_PGID"; sleep 15; kill -KILL -- -"$MY_PGID" 2>/dev/null; exit 3
    fi
  done < <(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader)
  for p in $FOREIGN; do
    if [ ! -d /proc/"$p" ]; then
      echo "$ts WATCHDOG: foreign pid $p gone; stopping pgid $MY_PGID" | tee -a "$LOG"
      kill -TERM -- -"$MY_PGID"; sleep 15; kill -KILL -- -"$MY_PGID" 2>/dev/null; exit 4
    fi
  done
  echo "$ts ok$line" >> "$LOG"
  sleep 5
done
