#!/usr/bin/env python3
"""Convert official medical image train splits to DiffusionVL ShareGPT JSON.

Supported datasets:
  * PATH-VQA (embedded images in parquet)
  * VQA-RAD (embedded images in parquet)
  * PMC-VQA v2 (CSV plus external figures)
  * SLAKE (JSON plus external images)

OmniMedVQA is intentionally excluded because it has no official train split.
MMMU and MedXpertQA are also excluded because the local copies only provide
dev/validation/test data.
"""

import argparse
import glob
import hashlib
import json
import os
import re
from collections import Counter
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image, ImageStat


DATASETS = ("path_vqa", "vqa_rad", "pmc_vqa", "slake")
LETTERS = ("A", "B", "C", "D")
YES_NO = {"yes", "no"}

OPEN_INSTRUCTION = (
    'Answer with a single word or short phrase. '
    'Put only the final answer in exactly one "\\boxed{}".'
)
BINARY_INSTRUCTION = (
    'Answer with only "yes" or "no". '
    'Put only the final answer in exactly one "\\boxed{}".'
)
MCQ_INSTRUCTION = (
    'You may provide brief reasoning. Then put only the final option letter '
    'in exactly one "\\boxed{}".'
)
ZH_OPEN_INSTRUCTION = '请用一个词或简短短语回答，并将最终答案仅放在一个“\\boxed{}”中。'
ZH_BINARY_INSTRUCTION = '请仅回答“是”或“否”，并将最终答案仅放在一个“\\boxed{}”中。'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        default="/home/noah/workspace/fuxiaojin/codes/medical_RL-main/data/raw",
        help="medical_RL-main data/raw directory",
    )
    parser.add_argument(
        "--processed-root",
        default="/home/noah/workspace/fuxiaojin/codes/medical_RL-main/data/processed",
        help="Existing processed root used to reuse PATH-VQA/VQA-RAD JPEGs",
    )
    parser.add_argument(
        "--output-dir",
        default="/home/noah/workspace/xuemaixuan/data/dvlm/dataset",
        help="Directory for the four independent ShareGPT JSON files",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Datasets to convert (default: all supported official train splits)",
    )
    parser.add_argument(
        "--verify-reused-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compare reused PATH/VQA-RAD JPEGs against embedded parquet images",
    )
    return parser.parse_args()


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_key_text(value):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(value).lower())).strip()


def normalize_yes_no(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def make_short_answer_prompt(question, answer, language="en"):
    is_binary = normalize_yes_no(answer) in YES_NO
    if language == "zh":
        instruction = ZH_BINARY_INSTRUCTION if is_binary else ZH_OPEN_INSTRUCTION
    else:
        instruction = BINARY_INSTRUCTION if is_binary else OPEN_INSTRUCTION
    return f"<image>\n{question}\n{instruction}", "closed" if is_binary else "open"


def make_mcq_prompt(question, choices):
    lines = ["<image>", f"Question: {question}", "Options:"]
    lines.extend(f"{letter}. {choices[letter]}" for letter in LETTERS)
    lines.append(MCQ_INSTRUCTION)
    return "\n".join(lines)


def make_sharegpt_record(sample_id, prompt, answer, image_path, data_source, **metadata):
    record = {
        "id": sample_id,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": f"\\boxed{{{answer}}}"},
        ],
        "image": os.path.abspath(image_path),
        "data_source": data_source,
        "split": "train",
        "gts": answer,
    }
    record.update(metadata)
    return record


def embedded_to_pil(image):
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, dict):
        if image.get("bytes") is not None:
            return Image.open(BytesIO(image["bytes"]))
        if image.get("path"):
            return Image.open(image["path"])
    raise TypeError(f"Unsupported embedded image type: {type(image)}")


def image_signature(image):
    """Small compression-tolerant fingerprint used to verify reused JPEG order."""
    sample = image.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    return sample


def verify_same_image(source, existing, source_name):
    with embedded_to_pil(source) as source_image, Image.open(existing) as saved_image:
        if source_image.size != saved_image.size:
            raise ValueError(
                f"Reused image size mismatch for {source_name}: "
                f"embedded={source_image.size}, saved={saved_image.size}, path={existing}"
            )
        source_sig = image_signature(source_image)
        saved_sig = image_signature(saved_image)
        difference = ImageStat.Stat(
            Image.fromarray(
                abs(
                    np.asarray(source_sig, dtype="int16")
                    - np.asarray(saved_sig, dtype="int16")
                ).astype("uint8")
            )
        ).mean
        if max(difference) > 12:
            raise ValueError(
                f"Reused image content mismatch for {source_name}: "
                f"mean RGB difference={difference}, path={existing}"
            )


def ensure_embedded_image(image, output_path, verify_reused, source_name):
    output_path = os.path.abspath(output_path)
    if os.path.isfile(output_path):
        if verify_reused:
            verify_same_image(image, output_path, source_name)
        return output_path, False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with embedded_to_pil(image) as pil_image:
        pil_image.convert("RGB").save(output_path, format="JPEG", quality=95)
    return output_path, True


def parquet_train_files(raw_dataset_dir):
    files = sorted(glob.glob(os.path.join(raw_dataset_dir, "data", "train-*.parquet")))
    if not files:
        files = sorted(glob.glob(os.path.join(raw_dataset_dir, "train-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No train parquet shards found under {raw_dataset_dir}")
    return files


def convert_embedded_vqa(dataset_name, raw_dir, processed_dir, verify_reused):
    records = []
    exported = 0
    global_index = 0
    image_dir = os.path.join(processed_dir, dataset_name, "images", "train")

    for shard_path in parquet_train_files(os.path.join(raw_dir, dataset_name)):
        frame = pd.read_parquet(shard_path)
        required = {"image", "question", "answer"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{shard_path} is missing columns: {required - set(frame.columns)}")

        for row in frame.itertuples(index=False):
            question = normalize_text(row.question)
            answer = normalize_text(row.answer)
            if not question or not answer:
                raise ValueError(f"{dataset_name} row {global_index} has an empty question/answer")

            image_path, was_exported = ensure_embedded_image(
                row.image,
                os.path.join(image_dir, f"{global_index:08d}.jpg"),
                verify_reused,
                f"{dataset_name}:{global_index}",
            )
            exported += int(was_exported)
            prompt, question_type = make_short_answer_prompt(question, answer)
            records.append(
                make_sharegpt_record(
                    f"{dataset_name.replace('_', '-')}-train-{global_index:08d}",
                    prompt,
                    answer,
                    image_path,
                    dataset_name,
                    question_type=question_type,
                    source_index=global_index,
                    source_shard=os.path.basename(shard_path),
                )
            )
            global_index += 1

    return records, {
        "input_rows": global_index,
        "output_rows": len(records),
        "exported_images": exported,
        "reused_images": len(records) - exported,
    }


def clean_choice(value, letter):
    if pd.isna(value):
        return ""
    return re.sub(
        rf"^{letter}\s*[:.)-]\s*", "", normalize_text(value), flags=re.IGNORECASE
    ).strip()


def normalize_answer_label(value):
    answer = normalize_text(value).upper()
    match = re.search(r"\b([ABCD])\b", answer)
    if match:
        return match.group(1)
    if answer[:1] in LETTERS:
        return answer[:1]
    raise ValueError(f"Cannot parse PMC-VQA answer label: {value!r}")


def pmc_qa_key(question, choices):
    return " || ".join(
        [normalize_key_text(question)]
        + [normalize_key_text(choices[letter]) for letter in LETTERS]
    )


def load_pmc_test_keys(test_path):
    frame = pd.read_csv(test_path)
    keys = set()
    for row in frame.to_dict("records"):
        choices = {
            letter: clean_choice(row.get(f"Choice {letter}"), letter)
            for letter in LETTERS
        }
        keys.add(pmc_qa_key(row.get("Question", ""), choices))
    return keys


def find_pmc_image(raw_dataset_dir, figure_path):
    relative = str(figure_path).lstrip("/").strip()
    candidates = (
        os.path.join(raw_dataset_dir, relative),
        os.path.join(raw_dataset_dir, "figures", relative),
        os.path.join(raw_dataset_dir, "images_extracted", relative),
        os.path.join(raw_dataset_dir, "images_extracted", "figures", relative),
        os.path.join(raw_dataset_dir, "images", relative),
        os.path.join(raw_dataset_dir, "images_2", relative),
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError(f"Cannot find PMC-VQA image {figure_path!r}")


def convert_pmc_vqa(raw_dir):
    dataset_dir = os.path.join(raw_dir, "pmc_vqa")
    train_path = os.path.join(dataset_dir, "train_2.csv")
    test_path = os.path.join(dataset_dir, "test_2.csv")
    frame = pd.read_csv(train_path)
    test_keys = load_pmc_test_keys(test_path)

    records = []
    invalid_rows = []
    decontaminated_rows = []
    for row_index, row in frame.iterrows():
        question = "" if pd.isna(row["Question"]) else normalize_text(row["Question"])
        choices = {
            letter: clean_choice(row[f"Choice {letter}"], letter)
            for letter in LETTERS
        }
        if not question or any(not choices[letter] for letter in LETTERS):
            invalid_rows.append(int(row_index))
            continue

        key = pmc_qa_key(question, choices)
        if key in test_keys:
            decontaminated_rows.append(int(row_index))
            continue

        answer = normalize_answer_label(row["Answer"])
        image_path = find_pmc_image(dataset_dir, row["Figure_path"])
        records.append(
            make_sharegpt_record(
                f"pmc-vqa-train-{row_index:08d}",
                make_mcq_prompt(question, choices),
                answer,
                image_path,
                "pmc_vqa",
                question_type="mcq",
                choices=choices,
                source_index=int(row_index),
                source_id=int(row["index"]) if not pd.isna(row.get("index")) else None,
                figure_path=str(row["Figure_path"]),
            )
        )

    return records, {
        "input_rows": len(frame),
        "output_rows": len(records),
        "invalid_rows": len(invalid_rows),
        "invalid_indices": invalid_rows,
        "decontaminated_rows": len(decontaminated_rows),
        "test_key_count": len(test_keys),
    }


def convert_slake(raw_dir):
    dataset_dir = os.path.join(raw_dir, "slake", "Slake1.0")
    train_path = os.path.join(dataset_dir, "train.json")
    image_root = os.path.join(dataset_dir, "imgs")
    with open(train_path, encoding="utf-8") as file:
        source = json.load(file)

    records = []
    empty_answer_qids = []
    for row in source:
        question = normalize_text(row["question"])
        answer = normalize_text(row["answer"])
        if not question:
            raise ValueError(f"SLAKE qid {row['qid']} has an empty question")
        if not answer:
            empty_answer_qids.append(row["qid"])
            continue

        image_path = os.path.abspath(os.path.join(image_root, row["img_name"]))
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"Missing SLAKE image: {image_path}")

        language = row.get("q_lang", "en")
        prompt, inferred_type = make_short_answer_prompt(question, answer, language)
        source_answer_type = str(row.get("answer_type", "")).strip().lower()
        question_type = "closed" if source_answer_type == "closed" else inferred_type
        records.append(
            make_sharegpt_record(
                f"slake-train-{row['qid']}",
                prompt,
                answer,
                image_path,
                "slake",
                question_type=question_type,
                q_lang=language,
                answer_type=row.get("answer_type"),
                base_type=row.get("base_type"),
                content_type=row.get("content_type"),
                modality=row.get("modality"),
                location=row.get("location"),
                img_id=row.get("img_id"),
                qid=row["qid"],
            )
        )

    return records, {
        "input_rows": len(source),
        "output_rows": len(records),
        "empty_answer_rows": len(empty_answer_qids),
        "empty_answer_qids": empty_answer_qids,
        "languages": dict(Counter(record["q_lang"] for record in records)),
    }


def write_json_atomic(records, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_path = f"{output_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.replace(temporary_path, output_path)


def main():
    args = parse_args()
    raw_root = os.path.abspath(os.path.expanduser(args.raw_root))
    processed_root = os.path.abspath(os.path.expanduser(args.processed_root))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))

    summary = {}
    for dataset_name in args.datasets:
        print(f"\nConverting {dataset_name}...")
        if dataset_name in {"path_vqa", "vqa_rad"}:
            records, stats = convert_embedded_vqa(
                dataset_name, raw_root, processed_root, args.verify_reused_images
            )
        elif dataset_name == "pmc_vqa":
            records, stats = convert_pmc_vqa(raw_root)
        else:
            records, stats = convert_slake(raw_root)

        output_path = os.path.join(output_dir, f"{dataset_name}_train_sharegpt.json")
        write_json_atomic(records, output_path)
        stats["output_path"] = output_path
        stats["file_size_bytes"] = os.path.getsize(output_path)
        summary[dataset_name] = stats
        print(json.dumps(stats, ensure_ascii=False, indent=2))

    print("\nConversion summary")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
