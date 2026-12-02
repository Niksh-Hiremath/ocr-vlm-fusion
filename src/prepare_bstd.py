"""Create grouped BSTD manifests for fusion without third-party packages.

Published OCR checkpoints may have trained on the full official BSTD train
split. Thus router training uses a grouped slice of the official test split,
with a separate final fusion evaluation slice.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def source_group(name: str) -> str:
    # Recognition crops normally end in _<polygon-number>.jpg. All word crops
    # from one scene image must stay in the same development split.
    stem = Path(name).stem
    return re.sub(r"_\d+$", "", stem)


def load_records(root: Path, official_split: str):
    annotation = root / f"{official_split}_recognition_data.json"
    with annotation.open(encoding="utf-8") as handle:
        data = json.load(handle)
    records = []
    for key, entry in data.items():
        image = Path(entry["path"])
        if image.parts and image.parts[0].lower() == "recognition":
            image = Path(*image.parts[1:])
        full_path = root / image
        records.append({
            "id": f"{official_split}:{key}",
            "path": str(full_path.resolve()),
            "language": str(entry["language"]).lower(),
            "text": str(entry["text"]),
            "source_group": source_group(key),
        })
    return records


def write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recognition-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fusion-train-fraction", type=float, default=0.4)
    parser.add_argument("--fusion-dev-fraction", type=float, default=0.3)
    parser.add_argument("--seed", default="bstd-fusion-v1")
    args = parser.parse_args()
    if not 0 < args.fusion_train_fraction < 1 or not 0 < args.fusion_dev_fraction < 1:
        parser.error("fusion fractions must be between 0 and 1")
    if args.fusion_train_fraction + args.fusion_dev_fraction >= 1:
        parser.error("fusion fractions must leave a final evaluation split")
    root = args.recognition_root.resolve()
    train = load_records(root, "train")
    test = load_records(root, "test")
    missing = [r["path"] for r in train + test if not Path(r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing; first: {missing[0]}")
    train_groups = {r["source_group"] for r in train}
    test_groups = {r["source_group"] for r in test}
    if train_groups & test_groups:
        raise SystemExit("source-image groups overlap official train and test")
    parts = {"ocr_train": [{**r, "split": "ocr_train"} for r in train],
             "fusion_train": [], "fusion_dev": [], "fusion_test": []}
    for record in test:
        value = int(hashlib.sha256((args.seed + record["source_group"]).encode()).hexdigest()[:12], 16) / 16**12
        if value < args.fusion_train_fraction:
            split = "fusion_train"
        elif value < args.fusion_train_fraction + args.fusion_dev_fraction:
            split = "fusion_dev"
        else:
            split = "fusion_test"
        parts[split].append({**record, "split": split})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, records in parts.items():
        write_jsonl(args.out_dir / f"{split}.jsonl", records)
        print(split, len(records), dict(sorted(Counter(r["language"] for r in records).items())))
    print("official train source groups:", len(train_groups))
    print("official test source groups:", len(test_groups))


if __name__ == "__main__":
    main()
