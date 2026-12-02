"""Cache IndicPhotoOCR cropped-word predictions using predicted script labels.

Install the official IndicPhotoOCR repository in the environment first.
"""

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from score import read_jsonl


def choose(records, maximum):
    if maximum is None:
        return records
    groups = defaultdict(list)
    for record in records:
        groups[record["language"]].append(record)
    chosen = []
    for language, items in groups.items():
        items.sort(key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        chosen.extend(items[:maximum])
    return sorted(chosen, key=lambda r: r["id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-per-language", type=int)
    parser.add_argument("--selected-manifest", type=Path)
    parser.add_argument("--language-mode", choices=["predicted", "oracle"],
                        default="predicted")
    args = parser.parse_args()
    from IndicPhotoOCR.ocr import OCR

    records = choose(list(read_jsonl(args.manifest)), args.max_per_language)
    if args.selected_manifest:
        args.selected_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.selected_manifest.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    completed = set()
    if args.out.exists():
        completed = {record["id"] for record in read_jsonl(args.out)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    system = OCR(verbose=False, identifier_lang="auto", device=args.device)
    with args.out.open("a", encoding="utf-8") as handle:
        for index, record in enumerate(records, 1):
            if record["id"] in completed:
                continue
            start = time.perf_counter()
            try:
                language = (system.identify(record["path"])
                            if args.language_mode == "predicted"
                            else record["language"])
                prediction, confidence = system.recognise(
                    record["path"], language, return_confidence=True)
                result = {
                    "id": record["id"], "prediction": str(prediction),
                    "confidence": float(confidence),
                    "predicted_language": str(language),
                    "seconds": time.perf_counter() - start,
                }
            except Exception as exc:
                result = {
                    "id": record["id"], "prediction": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "seconds": time.perf_counter() - start,
                }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 100 == 0:
                print(f"processed {index}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
