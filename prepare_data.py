"""Convert the Adaption export into chat-format JSONL for fine-tuning.

Usage: python prepare_data.py data/kisan_mitra_farmer_advisory.csv data/train.jsonl
"""
import csv
import json
import sys

from inference import SYSTEM


def main(src: str, dst: str) -> None:
    csv.field_size_limit(10**8)
    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
        for row in csv.DictReader(f):
            prompt = (row.get("enhanced_prompt") or row.get("prompt") or "").strip()
            answer = (row.get("enhanced_completion") or row.get("completion") or "").strip()
            if not prompt or not answer:
                continue
            out.write(json.dumps({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} examples to {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
