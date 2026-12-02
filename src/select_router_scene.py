"""Freeze balanced OCR/VLM router train/dev samples from grouped BSTD splits."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def select(records, per_language, exclude):
    by_language = defaultdict(list)
    for row in records:
        if row["id"] not in exclude:
            by_language[row["language"].lower()].append(row)
    if len(by_language) != 12:
        raise ValueError(f"Expected 12 languages; found {len(by_language)}")
    selected = []
    for language, rows in sorted(by_language.items()):
        rows.sort(key=lambda row: hashlib.sha256(
            ("confidence-router-v1:" + row["id"]).encode()).digest())
        if len(rows) < per_language:
            raise ValueError(f"Only {len(rows)} {language} records")
        selected.extend(rows[:per_language])
    return selected


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--old-pilot", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-per-language", type=int, default=100)
    parser.add_argument("--dev-per-language", type=int, default=50)
    args = parser.parse_args()
    old = {row["id"] for row in read_jsonl(args.old_pilot)}
    train = select(read_jsonl(args.train), args.train_per_language, set())
    dev = select(read_jsonl(args.dev), args.dev_per_language, old)
    if {r["source_group"] for r in train} & {r["source_group"] for r in dev}:
        raise ValueError("Source image leaked between train and dev")
    if {r["id"] for r in dev} & old:
        raise ValueError("Old exploratory pilot leaked into new dev")
    write(args.out_dir / "router_scene_train_1200.jsonl", train)
    write(args.out_dir / "router_scene_dev_600.jsonl", dev)
    print(json.dumps({"train": len(train), "dev": len(dev),
                      "excluded_old_pilot": len(old),
                      "train_groups": len({r['source_group'] for r in train}),
                      "dev_groups": len({r['source_group'] for r in dev})}))


if __name__ == "__main__":
    main()
