"""Teacher-forced probe: top-k logits at the last prompt position.

Runs the HF (self-contained) checkpoint once over a raw text prompt and prints
the ids/top-k, so the same position can be compared against SGLang's
`return_logprob` output.

    CUDA_VISIBLE_DEVICES=1 python sglang_adapter/probe_logits.py \
        --model <self-contained ckpt> --family openpangu \
        --question "What text is in this image?" --filler "，，，，，"
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXT_TEMPLATES = {
    "qwen3vl": "<|im_start|>user\n{q}{filler}<|im_end|>\n<|im_start|>assistant\n",
    "openpangu": "<s>[unused9]系统：[unused10][unused9]用户：{q}{filler}[unused10][unused9]助手：",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", default="openpangu")
    ap.add_argument("--question", required=True)
    ap.add_argument("--filler", default="")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--bd3", action="store_true")
    ap.add_argument("--causal_rows", action="store_true")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--mask_id", type=int, default=46014)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    text = TEXT_TEMPLATES[a.family].format(q=a.question, filler=a.filler)
    ids = tok(text)["input_ids"]
    print("prompt_ids", ids)

    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model, trust_remote_code=True, torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .eval()
        .to("cuda:0")
    )
    with torch.inference_mode():
        ids_t = torch.tensor([ids], device="cuda:0")
        emb = model.get_input_embeddings()(ids_t)
        out = model(inputs_embeds=emb)
    logits = out.logits[0, -1].float()
    top = torch.topk(logits, a.topk)
    print(json.dumps({
        "prompt_len": len(ids),
        "top_ids": top.indices.tolist(),
        "top_logits": [round(float(x), 4) for x in top.values],
        "last_id_logit": round(float(logits[ids[-1]]), 4),
    }, ensure_ascii=False))

    if a.bd3 and getattr(a, "causal_rows", False):
        # Same canvas but with a purely causal mask, to tell apart a chunk path
        # that is (wrongly) causal from one that is block-bidirectional.
        n = len(ids) + a.block
        canvas = ids + [a.mask_id] * a.block
        ids_t = torch.tensor([canvas], device="cuda:0")
        emb = model.get_input_embeddings()(ids_t)
        neg = torch.finfo(emb.dtype).min
        mask4d = torch.full((1, 1, n, n), neg, dtype=emb.dtype, device="cuda:0")
        idx = torch.arange(n, device="cuda:0")
        mask4d.masked_fill_((idx[None, :] <= idx[:, None])[None, None], 0.0)
        pos = torch.arange(n, device="cuda:0").unsqueeze(0)
        out = model.model(
            inputs_embeds=emb,
            attention_mask={"full_attention": mask4d, "sliding_attention": mask4d},
            position_ids=pos,
            use_cache=False,
            store_kv=False,
        )
        gl_all = model.lm_head(out[0][0]).float()
        rows = {}
        for pos_i in range(len(ids) - 4, len(ids)):
            t = torch.topk(gl_all[pos_i], a.topk)
            rows[pos_i] = {
                "top_ids": t.indices.tolist(),
                "top_logits": [round(float(x), 3) for x in t.values],
            }
        print(json.dumps({"causal_prompt_rows": rows}, ensure_ascii=False))

    if a.bd3:
        # Reproduce the BD3-LM canvas forward: prompt + one block of masks,
        # bidirectional attention inside each block, causal across blocks.
        mask_id = a.mask_id
        block = a.block
        canvas = ids + [mask_id] * block
        n = len(canvas)
        ids_t = torch.tensor([canvas], device="cuda:0")
        emb = model.get_input_embeddings()(ids_t)
        idx = torch.arange(n, device="cuda:0")
        blk_end = ((idx // block + 1) * block - 1).clamp(max=n - 1)
        allowed = idx[None, :] <= blk_end[:, None]
        min_value = torch.finfo(emb.dtype).min
        mask4d = torch.zeros((1, 1, n, n), dtype=emb.dtype, device="cuda:0")
        mask4d.masked_fill_(~allowed[None, None], min_value)
        pos = torch.arange(n, device="cuda:0").unsqueeze(0)
        # Call the inner model, like generate_with_bd3lm does: the outer
        # wrapper replaces any 4D mask with a pure causal one.
        out = model.model(
            inputs_embeds=emb,
            attention_mask={"full_attention": mask4d, "sliding_attention": mask4d},
            position_ids=pos,
            use_cache=False,
            store_kv=False,
        )
        hidden = out[0]
        gl = model.lm_head(hidden[0, len(ids):]).float()
        # Also dump the prompt rows of interest (last two block rows of the
        # prompt) so the chunked-prefill path can be compared row by row.
        gl_all = model.lm_head(hidden[0]).float()
        slots = []
        for i in range(block):
            t = torch.topk(gl[i], a.topk)
            slots.append({
                "slot": i,
                "top_ids": t.indices.tolist(),
                "top_logits": [round(float(x), 4) for x in t.values],
            })
        print(json.dumps({"bd3_canvas_len": n, "slots": slots}, ensure_ascii=False))
        rows = {}
        for pos in range(len(ids) - 4, len(ids)):
            t = torch.topk(gl_all[pos], a.topk)
            rows[pos] = {
                "top_ids": t.indices.tolist(),
                "top_logits": [round(float(x), 3) for x in t.values],
            }
        print(json.dumps({"prompt_rows": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
