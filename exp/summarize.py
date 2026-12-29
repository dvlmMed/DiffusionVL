"""Summarise tau_sweep shards into an accuracy / NFE / latency table."""
import collections
import glob
import json
import statistics as st
import sys

pattern = sys.argv[1] if len(sys.argv) > 1 else "/public/users/xuemaixuan/codes/DiffusionVL/exp/out/tau_shard*.jsonl"
rows = []
for f in glob.glob(pattern):
    for line in open(f):
        if line.strip():
            rows.append(json.loads(line))

by = collections.defaultdict(list)
for r in rows:
    by[r["config"]].append(r)

# Only compare on samples every config finished without error.
ids_per_cfg = [{r["id"] for r in v if "error" not in r} for v in by.values()]
common = set.intersection(*ids_per_cfg) if ids_per_cfg else set()

base = by.get("static_s8")
base_map = {r["id"]: r for r in base} if base else {}

order = ["static_s8", "static_s4", "static_s2", "thr_0.95", "thr_0.90", "thr_0.80", "thr_0.70", "thr_0.60", "thr_0.50"]
print(f"common samples: {len(common)}\n")
hdr = f"{'config':10s} {'acc':>6s} {'boxed':>6s} {'tok/NFE':>8s} {'NFE':>6s} {'tok':>6s} {'sec':>6s} {'speedup':>8s} {'=s8 ans':>8s}"
print(hdr)
print("-" * len(hdr))
base_sec = None
for name in order:
    if name not in by:
        continue
    v = [r for r in by[name] if r["id"] in common]
    if not v:
        continue
    acc = sum(r["ok"] for r in v) / len(v)
    bx = sum(r["boxed"] is not None for r in v) / len(v)
    nfe = sum(r["nfe"] for r in v)
    tok = sum(r["ntokens"] for r in v)
    sec = sum(r["seconds"] for r in v)
    if name == "static_s8":
        base_sec = sec
    agree = None
    if base_map:
        agree = sum(
            (r["boxed"] or "").lower() == (base_map[r["id"]]["boxed"] or "").lower() for r in v
        ) / len(v)
    sp = f"{base_sec / sec:.2f}x" if base_sec else "-"
    print(
        f"{name:10s} {acc:6.1%} {bx:6.1%} {tok / nfe:8.2f} {nfe / len(v):6.0f} "
        f"{tok / len(v):6.0f} {sec / len(v):6.2f} {sp:>8s} {agree:8.1%}"
    )
