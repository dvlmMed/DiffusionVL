import json, glob, collections

root = "/public/users/xuemaixuan/data/dvlm/eval_results_parallel/grpo336_distill_qwen38_633k_sft_5ep-bs64_step8-ckpt39590/SLAKE"
ev = []
for f in sorted(glob.glob(root + "/results_*.json")):
    ev.extend(json.load(open(f)))
print("eval rows:", len(ev))

data = json.load(open("/public/users/rocket/Dataset/dvlm_distill_qwen38/SLAKE/data_all.json"))
q2img = collections.defaultdict(list)
for i, r in enumerate(data):
    human = r["conversations"][0]["value"].replace("<image>", "").strip()
    q2img[human].append(r["image"][0])
print("distill rows:", len(data), "unique q:", len(q2img))

hit = sum(1 for r in ev if r["question"].strip() in q2img)
print("eval questions found in distill data:", hit, "/", len(ev))

norm = lambda s: " ".join(s.lower().replace("?", "").replace(".", "").split())
q2img_n = collections.defaultdict(list)
for q, imgs in q2img.items():
    q2img_n[norm(q)].extend(imgs)
hit2 = sum(1 for r in ev if norm(r["question"]) in q2img_n)
print("normalized hits:", hit2, "/", len(ev))
