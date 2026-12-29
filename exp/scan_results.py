import json, glob, os, sys, re

root = "/public/users/xuemaixuan/data/dvlm/eval_results_parallel"
rows = []
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d, "SLAKE")
    files = sorted(glob.glob(os.path.join(p, "results_*.json")))
    if not files:
        continue
    n = boxed = 0
    lens = []
    for f in files:
        try:
            data = json.load(open(f))
        except Exception:
            continue
        for r in data:
            resp = r.get("response") or ""
            n += 1
            lens.append(len(resp))
            if "\\boxed" in resp:
                boxed += 1
    if n:
        rows.append((d, n, boxed / n, sum(lens) / len(lens)))

for d, n, b, L in rows:
    print(f"{d:70s} n={n:5d} boxed={b:5.1%} avg_len={L:7.0f}")
