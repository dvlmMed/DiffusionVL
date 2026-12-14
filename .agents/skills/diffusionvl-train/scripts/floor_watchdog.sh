#!/bin/bash
# Memory-floor watchdog for a LONG job that shares GPUs with someone else's short jobs.
#
# Usage: floor_watchdog.sh <my_pgid> <log> <gpu_indices,comma-sep>
#   env: MIN_FREE_MIB (default 8000)  CONSEC (default 2 samples in a row)  LOG_EVERY (default 12 = ~60 s)
#
# Unlike gpu_share_watchdog.sh it does NOT stop my job when a neighbour PID disappears (a neighbour
# finishing is the normal case). It only acts when free memory on one of the GPUs stays below the floor,
# i.e. when someone could be squeezed, and then signals ONLY <my_pgid> (TERM, KILL after 20 s).
#
# MIN_FREE_MIB=0 turns it into a pure logger: free memory is never below 0, so it never signals.
# Then an OOM ends whichever process hits it first, mine included. Use it when you accept that risk.
#
# <my_pgid> is the process group of the job you started (the tmux command's bash). Read it with
#   ps -o pgid= -p <pid of run_chain bash>
# not from `$!`, because setsid may fork. It is refused if it is this script's own group or < 2.
set -u
MY_PGID=$1; LOG=$2; GPUS=$3
MIN_FREE_MIB=${MIN_FREE_MIB:-8000}
CONSEC=${CONSEC:-2}
LOG_EVERY=${LOG_EVERY:-12}
OWN_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
if ! [[ "$MY_PGID" =~ ^[0-9]+$ ]] || [ "$MY_PGID" -lt 2 ] || [ "$MY_PGID" = "$OWN_PGID" ]; then
  echo "refusing pgid '$MY_PGID' (own pgid $OWN_PGID)" >&2; exit 2
fi
bad=0; n=0
while kill -0 -- -"$MY_PGID" 2>/dev/null; do
  ts=$(date '+%F %T'); line=""; low=""
  while IFS=, read -r idx free used; do
    idx=${idx// /}; free=${free// MiB/}; free=${free// /}; used=${used// MiB/}; used=${used// /}
    case ",$GPUS," in *",$idx,"*) ;; *) continue;; esac
    line="$line gpu$idx=${used}"
    [ "$free" -lt "$MIN_FREE_MIB" ] && low="$low $idx(free=${free})"
  done < <(nvidia-smi --query-gpu=index,memory.free,memory.used --format=csv,noheader 2>/dev/null)
  if [ -n "$low" ]; then bad=$((bad + 1)); else bad=0; fi
  if [ "$bad" -ge "$CONSEC" ]; then
    echo "$ts WATCHDOG: free memory below ${MIN_FREE_MIB} MiB on:$low (used MiB:$line); stopping pgid $MY_PGID" | tee -a "$LOG"
    kill -TERM -- -"$MY_PGID"; sleep 20; kill -KILL -- -"$MY_PGID" 2>/dev/null
    exit 3
  fi
  n=$((n + 1))
  [ $((n % LOG_EVERY)) -eq 1 ] && echo "$ts ok used MiB:$line" >> "$LOG"
  sleep 5
done
echo "$(date '+%F %T') watched pgid $MY_PGID ended; watchdog exits" >> "$LOG"
