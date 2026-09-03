#!/usr/bin/env python3
"""Convert a SLAKE split to the ShareGPT format used by DiffusionVL.

The source JSON contains one VQA item per record. The output keeps that
one-question/one-answer granularity because DiffusionVL's multimodal data loader
expects exactly one image placeholder for the associated image.
"""

import argparse
import json
import os
from collections import Counter


EN_SUFFIX = (
    'Answer with a single word or short phrase. '
    'Put only the final answer in exactly one "\\boxed{}".'
)
ZH_SUFFIX = '请用一个词或简短短语回答，并将最终答案仅放在一个“\\boxed{}”中。'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="SLAKE split JSON")
    parser.add_argument("--output", required=True, help="Output ShareGPT JSON")
    parser.add_argument(
        "--image-root",
        help="Directory containing xmlab*/source.jpg; defaults to <input-dir>/imgs",
    )
    parser.add_argument(
        "--language",
        choices=("all", "en", "zh"),
        default="all",
        help="Optional language filter (default: preserve the complete split)",
    )
    return parser.parse_args()


def convert(records, image_root, split, language):
    converted = []
    missing_images = []
    empty_answer_qids = []

    for record in records:
        q_lang = record.get("q_lang", "en")
        if language != "all" and q_lang != language:
            continue

        image_path = os.path.abspath(os.path.join(image_root, record["img_name"]))
        if not os.path.isfile(image_path):
            missing_images.append(image_path)
            continue

        suffix = ZH_SUFFIX if q_lang == "zh" else EN_SUFFIX
        prompt = f'<image>\n{record["question"].strip()}\n{suffix}'
        answer = str(record["answer"]).strip()
        if not answer:
            empty_answer_qids.append(record["qid"])
            continue

        converted.append(
            {
                "id": f'slake-{split}-{record["qid"]}',
                "conversations": [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": f"\\boxed{{{answer}}}"},
                ],
                "image": image_path,
                "data_source": "slake",
                "split": split,
                "gts": answer,
                "q_lang": q_lang,
                "answer_type": record.get("answer_type"),
                "base_type": record.get("base_type"),
                "content_type": record.get("content_type"),
                "img_id": record.get("img_id"),
                "qid": record["qid"],
            }
        )

    if missing_images:
        preview = "\n".join(missing_images[:10])
        raise FileNotFoundError(
            f"{len(missing_images)} referenced images are missing. First paths:\n{preview}"
        )

    return converted, empty_answer_qids


def main():
    args = parse_args()
    input_path = os.path.abspath(args.input)
    output_path = os.path.abspath(args.output)
    image_root = os.path.abspath(
        args.image_root or os.path.join(os.path.dirname(input_path), "imgs")
    )
    split = os.path.splitext(os.path.basename(input_path))[0]

    with open(input_path, encoding="utf-8") as file:
        records = json.load(file)
    if not isinstance(records, list):
        raise TypeError(f"Expected a JSON list in {input_path}")

    converted, empty_answer_qids = convert(records, image_root, split, args.language)
    if not converted:
        raise ValueError("No records remained after conversion")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(converted, file, ensure_ascii=False, indent=2)
        file.write("\n")

    languages = Counter(item["q_lang"] for item in converted)
    answer_types = Counter(item["answer_type"] for item in converted)
    print(f"Input:         {input_path}")
    print(f"Image root:    {image_root}")
    print(f"Output:        {output_path}")
    print(f"Samples:       {len(converted)}")
    print(
        f"Skipped empty: {len(empty_answer_qids)}"
        + (f" (qids: {empty_answer_qids})" if empty_answer_qids else "")
    )
    print(f"Languages:     {dict(languages)}")
    print(f"Answer types:  {dict(answer_types)}")
    print(f"Unique images: {len({item['image'] for item in converted})}")


if __name__ == "__main__":
    main()
