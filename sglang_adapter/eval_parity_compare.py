#!/usr/bin/env python3
"""Compare MedEvalKit SGLang parity results against the HF batch-1 baseline.

Both sides are scored with MedEvalKit's own dataset.cal_metrics so the
comparison uses identical prompts, answer normalization and rule-based judges.
HF baseline results were produced with 4 chunks (results_0..3.json), whose
concatenation in results.json is chunk-major; this script reconstructs the
original dataset-index order before selecting the same subset as SGLang.
"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

MEDEVAL_REPO = Path("/public/users/xuemaixuan/codes/MedEvalKit_v2")
VENDOR = MEDEVAL_REPO / ".agents/skills/dvlm-parallel-eval/vendor_py"
for p in (str(VENDOR), str(MEDEVAL_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("use_llm_judge", "False")

from utils.SLAKE.SLAKE import SLAKE  # noqa: E402
from utils.VQA_RAD.VQA_RAD import VQA_RAD  # noqa: E402
from utils.PATH_VQA.PATH_VQA import PATH_VQA  # noqa: E402
from utils.PMC_VQA.PMC_VQA import PMC_VQA  # noqa: E402
from utils.utils import extract_final_answer  # noqa: E402

DATASET_CLASSES = {
    "SLAKE": SLAKE,
    "VQA_RAD": VQA_RAD,
    "PATH_VQA": PATH_VQA,
    "PMC_VQA": PMC_VQA,
}


def load_hf_by_index(ds_dir: Path):
    """Return (records_by_original_index, chunk_count)."""
    chunk_files = sorted(
        ds_dir.glob("results_[0-9]*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    if chunk_files:
        nchunks = len(chunk_files)
        chunks = []
        for c in range(nchunks):
            path = ds_dir / f"results_{c}.json"
            if not path.exists():
                raise FileNotFoundError(f"missing HF chunk {path}")
            chunks.append(json.load(open(path, encoding="utf-8")))
        records = {}
        for c, chunk in enumerate(chunks):
            for j, rec in enumerate(chunk):
                idx = c + j * nchunks
                if idx in records:
                    raise ValueError(f"duplicate HF index {idx} in {ds_dir}")
                records[idx] = rec
        if len(records) == 0:
            raise ValueError(f"empty HF chunks in {ds_dir}")
        return records, nchunks
    path = ds_dir / "results.json"
    records = json.load(open(path, encoding="utf-8"))
    return {i: rec for i, rec in enumerate(records)}, 1


def load_sglang_records(ds_dir: Path, nchunks: int, chunk_idx: int):
    chunk_files = sorted(
        ds_dir.glob("results_[0-9]*.json"),
        key=lambda p: int(p.stem.split("_")[1]),
    )
    # A full SGLang run produced with MedEvalKit --num_chunks N>1 leaves
    # results_0..N-1.json plus a chunk-major results.json (base_dataset
    # concatenates chunks in order, not original dataset order).  When doing
    # a full-dataset comparison (chunk-map N=1) with multiple chunk files
    # present, merge them back to the original dataset order using the same
    # idx = c + j*N formula as the HF baseline.
    if nchunks == 1 and len(chunk_files) > 1:
        file_chunks = max(int(p.stem.split("_")[1]) for p in chunk_files) + 1
        chunks = []
        for c in range(file_chunks):
            path = ds_dir / f"results_{c}.json"
            if not path.exists():
                raise FileNotFoundError(f"missing SGLang chunk {path}")
            chunks.append(json.load(open(path, encoding="utf-8")))
        by_idx = {}
        for c, chunk in enumerate(chunks):
            for j, rec in enumerate(chunk):
                idx = c + j * file_chunks
                if idx in by_idx:
                    raise ValueError(f"duplicate SGLang index {idx} in {ds_dir}")
                by_idx[idx] = rec
        if sorted(by_idx) != list(range(len(by_idx))):
            raise ValueError(
                f"SGLang chunks in {ds_dir} are not a complete contiguous "
                f"dataset (chunks={file_chunks}, records={len(by_idx)})"
            )
        return [by_idx[i] for i in range(len(by_idx))]
    if nchunks == 1:
        path = ds_dir / "results.json"
    else:
        path = ds_dir / f"results_{chunk_idx}.json"
    if not path.exists():
        raise FileNotFoundError(f"missing SGLang results: {path}")
    return json.load(open(path, encoding="utf-8"))


def norm_answer(resp: str) -> str:
    try:
        ans = extract_final_answer(resp)
    except Exception:
        ans = resp
    return " ".join(str(ans).lower().split())


def mcnemar_p(hf_only: int, sgl_only: int) -> float:
    n = hf_only + sgl_only
    if n == 0:
        return 1.0
    k = min(hf_only, sgl_only)
    # exact two-sided binomial test p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def avg_tokens(metrics, scored):
    val = metrics.get("avg_response_tokens")
    if val is not None:
        return val
    vals = [
        r.get("response_token_count")
        for r in scored
        if isinstance(r.get("response_token_count"), (int, float))
    ]
    return sum(vals) / len(vals) if vals else None


def score_records(ds_name: str, records, dataset_path: str):
    cls = DATASET_CLASSES[ds_name]
    ds = cls(None, dataset_path, "/tmp")
    out = copy.deepcopy(records)
    metrics, scored = ds.cal_metrics(out)
    return metrics, scored


def check_alignment(ds_name: str, hf_rec, sgl_rec, original_idx: int):
    fields = ["question", "answer", "prompt"]
    if ds_name == "PMC_VQA":
        fields = ["prompt", "answer", "choices"]
    for field in fields:
        if field in hf_rec and field in sgl_rec:
            if hf_rec[field] != sgl_rec[field]:
                raise AssertionError(
                    f"{ds_name} idx={original_idx} field {field} differs:\n"
                    f"  HF : {str(hf_rec[field])[:200]!r}\n"
                    f"  SGL: {str(sgl_rec[field])[:200]!r}"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-root", required=True)
    ap.add_argument("--sglang-root", required=True)
    ap.add_argument("--datasets", default="SLAKE,VQA_RAD,PATH_VQA,PMC_VQA")
    ap.add_argument(
        "--chunk-map",
        default="",
        help="Comma list DATASET=num_chunks:chunk_idx; default 1:0",
    )
    ap.add_argument(
        "--datasets-path",
        default="/public/users/fuxiaojin/codes/medical_RL-main/data/raw",
    )
    ap.add_argument("--out-summary", default="")
    ap.add_argument("--out-samples", default="")
    args = ap.parse_args()

    chunk_map = {}
    for item in args.chunk_map.split(","):
        item = item.strip()
        if not item:
            continue
        name, spec = item.split("=")
        n, idx = spec.split(":")
        chunk_map[name.strip()] = (int(n), int(idx))

    summary = {}
    sample_diffs = []
    total_hf = total_sgl = total_n = 0
    for ds_name in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        nchunks, chunk_idx = chunk_map.get(ds_name, (1, 0))
        hf_dir = Path(args.hf_root) / ds_name
        sgl_dir = Path(args.sglang_root) / ds_name
        hf_by_idx, hf_nchunks = load_hf_by_index(hf_dir)
        sgl_records = load_sglang_records(sgl_dir, nchunks, chunk_idx)
        if nchunks == 1 and len(sgl_records) != len(hf_by_idx):
            raise AssertionError(
                f"{ds_name}: full comparison expected {len(hf_by_idx)} records, "
                f"got {len(sgl_records)} (incomplete results?)"
            )
        indices = [chunk_idx + j * nchunks for j in range(len(sgl_records))]
        missing = [i for i in indices if i not in hf_by_idx]
        if missing:
            raise KeyError(
                f"{ds_name}: {len(missing)} subset indices missing in HF baseline, "
                f"first={missing[:5]}"
            )
        hf_records = []
        for j, (idx, sgl_rec) in enumerate(zip(indices, sgl_records)):
            hf_rec = hf_by_idx[idx]
            check_alignment(ds_name, hf_rec, sgl_rec, idx)
            hf_records.append(hf_rec)

        dataset_path = str(Path(args.datasets_path) / ds_name)
        hf_metrics, hf_scored = score_records(ds_name, hf_records, dataset_path)
        sgl_metrics, sgl_scored = score_records(ds_name, sgl_records, dataset_path)

        hf_corr = [bool(r.get("correct")) for r in hf_scored]
        sgl_corr = [bool(r.get("correct")) for r in sgl_scored]
        hf_right = sum(hf_corr)
        sgl_right = sum(sgl_corr)
        n = len(hf_corr)
        hf_only = sum(1 for a, b in zip(hf_corr, sgl_corr) if a and not b)
        sgl_only = sum(1 for a, b in zip(hf_corr, sgl_corr) if not a and b)
        same_correct = n - hf_only - sgl_only
        exact_resp = sum(
            1 for a, b in zip(hf_scored, sgl_scored)
            if a.get("response") == b.get("response")
        )
        same_final = sum(
            1 for a, b in zip(hf_scored, sgl_scored)
            if norm_answer(a.get("response", "")) == norm_answer(b.get("response", ""))
        )
        # longest common character prefix ratio
        prefix_chars = 0
        total_len = 0
        for a, b in zip(hf_scored, sgl_scored):
            ra = a.get("response", "")
            rb = b.get("response", "")
            m = 0
            for ca, cb in zip(ra, rb):
                if ca != cb:
                    break
                m += 1
            prefix_chars += m
            total_len += max(1, len(ra))
        entry = {
            "n": n,
            "hf_right": hf_right,
            "sglang_right": sgl_right,
            "hf_acc": hf_right / n,
            "sglang_acc": sgl_right / n,
            "delta_pp": 100.0 * (sgl_right - hf_right) / n,
            "same_correct": same_correct,
            "same_correct_rate": same_correct / n,
            "hf_only_correct": hf_only,
            "sglang_only_correct": sgl_only,
            "mcnemar_p": mcnemar_p(hf_only, sgl_only),
            "exact_response_match": exact_resp,
            "exact_response_rate": exact_resp / n,
            "same_normalized_final_answer": same_final,
            "same_normalized_final_answer_rate": same_final / n,
            "mean_common_prefix_chars": prefix_chars / n,
            "mean_common_prefix_ratio": prefix_chars / max(1, total_len),
            "hf_avg_response_tokens": avg_tokens(hf_metrics, hf_scored),
            "sglang_avg_response_tokens": avg_tokens(sgl_metrics, sgl_scored),
            "hf_metrics_total": hf_metrics.get("total metrics"),
            "sglang_metrics_total": sgl_metrics.get("total metrics"),
            "hf_metrics": hf_metrics,
            "sglang_metrics": sgl_metrics,
            "subset": {
                "num_chunks": nchunks,
                "chunk_idx": chunk_idx,
                "hf_chunk_count_inferred": hf_nchunks,
                "count": len(indices),
                "first_indices": indices[:8],
                "last_indices": indices[-8:],
            },
        }
        summary[ds_name] = entry
        total_hf += hf_right
        total_sgl += sgl_right
        total_n += n
        for idx, j, a, b in zip(indices, range(n), hf_scored, sgl_scored):
            if bool(a.get("correct")) != bool(b.get("correct")) or a.get("response") != b.get("response"):
                sample_diffs.append(
                    {
                        "dataset": ds_name,
                        "dataset_index": idx,
                        "question": a.get("question") or a.get("prompt"),
                        "answer": a.get("answer"),
                        "hf_correct": bool(a.get("correct")),
                        "sglang_correct": bool(b.get("correct")),
                        "hf_final": norm_answer(a.get("response", "")),
                        "sglang_final": norm_answer(b.get("response", "")),
                        "hf_response": a.get("response"),
                        "sglang_response": b.get("response"),
                    }
                )
        print(
            f"{ds_name}: n={n} HF={hf_right}/{n} ({100*hf_right/n:.2f}%) "
            f"SGL={sgl_right}/{n} ({100*sgl_right/n:.2f}%) "
            f"delta={100.0*(sgl_right-hf_right)/n:+.2f}pp "
            f"same_correct={same_correct}/{n} exact_resp={exact_resp}/{n} "
            f"mcnemar_p={entry['mcnemar_p']:.4f}"
        )
        print(
            f"  hf_only={hf_only} sgl_only={sgl_only} "
            f"same_final={same_final}/{n} "
            f"prefix_ratio={entry['mean_common_prefix_ratio']:.3f} "
            f"avg_tok HF={entry['hf_avg_response_tokens']} "
            f"SGL={entry['sglang_avg_response_tokens']}"
        )

    summary["_total"] = {
        "n": total_n,
        "hf_right": total_hf,
        "sglang_right": total_sgl,
        "hf_acc": total_hf / total_n if total_n else 0.0,
        "sglang_acc": total_sgl / total_n if total_n else 0.0,
        "delta_pp": 100.0 * (total_sgl - total_hf) / total_n if total_n else 0.0,
    }
    print(
        f"TOTAL: n={total_n} HF={total_hf}/{total_n} "
        f"({100*total_hf/total_n if total_n else 0:.2f}%) "
        f"SGL={total_sgl}/{total_n} "
        f"({100*total_sgl/total_n if total_n else 0:.2f}%) "
        f"delta={summary['_total']['delta_pp']:+.2f}pp"
    )
    if args.out_summary:
        Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
        json.dump(summary, open(args.out_summary, "w", encoding="utf-8"), indent=2)
        print("wrote", args.out_summary)
    if args.out_samples:
        Path(args.out_samples).parent.mkdir(parents=True, exist_ok=True)
        json.dump(sample_diffs, open(args.out_samples, "w", encoding="utf-8"), indent=2)
        print("wrote", args.out_samples, "diff records:", len(sample_diffs))


if __name__ == "__main__":
    main()
