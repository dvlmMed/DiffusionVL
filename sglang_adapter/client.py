"""Send one image+question to a running DiffusionVL SGLang server.

    python sglang_adapter/client.py <image> "<question>" [--port 31000] [--max_tokens 128]
"""
import argparse
import base64
import json
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("question")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument(
        "--pad",
        type=int,
        default=0,
        help="append N newlines to the question (shifts the prompt length).",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="post the question as a raw prompt to /generate and print output_ids",
    )
    a = ap.parse_args()
    question = a.question + "\n" * a.pad

    if a.raw:
        # Build the chat prompt in Python so the trailing newline survives; the
        # shell strips trailing newlines from arguments, which shifts the prompt.
        raw_text = (
            "<|im_start|>user\n"
            "<|vision_start|><|image_pad|><|vision_end|>"
            f"{question}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        payload = {
            "text": raw_text,
            "image_data": a.image,
            "sampling_params": {"max_new_tokens": a.max_tokens, "temperature": 0},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{a.port}/generate",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=900) as resp:
            body = json.loads(resp.read())
        print(f"[raw] {time.time() - t0:.2f}s n_prompt={body.get('meta_info', {}).get('prompt_tokens')}")
        print(f"[raw_ids] {body.get('output_ids')}")
        print(f"[raw_text] {body.get('text')!r}")
        return

    b64 = base64.b64encode(open(a.image, "rb").read()).decode()
    payload = {
        "model": "diffusionvl",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": a.question},
            ],
        }],
        "max_tokens": a.max_tokens,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{a.port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        body = json.loads(resp.read())
    dt = time.time() - t0
    choice = body["choices"][0]
    text = choice["message"]["content"]
    usage = body.get("usage", {})
    print(text)
    print(f"\n[sglang] {dt:.2f}s  completion_tokens={usage.get('completion_tokens')} "
          f"prompt_tokens={usage.get('prompt_tokens')} finish={choice.get('finish_reason')}")


if __name__ == "__main__":
    main()
