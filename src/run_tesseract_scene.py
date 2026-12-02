"""Cache Tesseract word-crop OCR without using the reference language.

All 12 languages are supplied to Tesseract for each crop. This is slower than
oracle language routing, but keeps the comparison deployable and independent
of the ground-truth labels. TSV word confidences are stored raw; they are not
treated as calibrated probabilities.
"""

import argparse
import csv
import io
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


LANGS = "asm+ben+eng+guj+hin+kan+mal+mar+ori+pan+tam+tel"
ROUTED_LANGS = {"assamese": "asm+ben", "bengali": "asm+ben",
                "english": "eng", "gujarati": "guj",
                "hindi": "hin+mar", "marathi": "hin+mar",
                "kannada": "kan", "malayalam": "mal", "odia": "ori",
                "punjabi": "pan", "tamil": "tam", "telugu": "tel"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def recognize(path, languages, psm, timeout):
    executable = shlex.split(os.environ.get("TESSERACT_EXECUTABLE", "tesseract"))
    command = executable + [str(path), "stdout", "-l", languages,
               "--psm", str(psm), "-c", "tessedit_create_tsv=1"]
    process = subprocess.run(command, text=True, capture_output=True,
                             timeout=timeout, check=False)
    if process.returncode:
        raise RuntimeError(process.stderr.strip()[:250])
    words = []
    confidences = []
    for item in csv.DictReader(io.StringIO(process.stdout), delimiter="\t"):
        word = item.get("text", "").strip()
        if not word:
            continue
        words.append(word)
        try:
            conf = float(item.get("conf", -1))
            if conf >= 0:
                confidences.append(conf / 100.0)
        except ValueError:
            pass
    return " ".join(words), confidences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--languages", default=LANGS)
    parser.add_argument("--route-ocr", type=Path,
                        help="Use another OCR's predicted language to choose a script-family model; never use reference labels")
    parser.add_argument("--psm", type=int, default=7)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    records = list(read_jsonl(args.manifest))
    routes = ({row["id"]: str(row.get("predicted_language", "")).lower()
               for row in read_jsonl(args.route_ocr)} if args.route_ocr else {})
    if args.limit:
        records = records[:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = {row["id"] for row in read_jsonl(args.out)} if args.out.exists() else set()
    with args.out.open("a", encoding="utf-8") as stream:
        for index, item in enumerate(records, 1):
            if item["id"] in completed:
                continue
            start = time.perf_counter()
            route = routes.get(item["id"], "")
            languages = ROUTED_LANGS.get(route, args.languages) if args.route_ocr else args.languages
            result = {"id": item["id"], "prediction": "", "engine": "tesseract",
                      "languages": languages, "route_source": "indicphotoocr" if args.route_ocr else "none",
                      "psm": args.psm,
                      "tesseract_version": os.environ.get("TESSERACT_VERSION", "")}
            try:
                text, confidence = recognize(item["path"], languages,
                                             args.psm, args.timeout)
                result["prediction"] = text
                result["confidence"] = (sum(confidence) / len(confidence)
                                        if confidence else None)
                result["min_word_confidence"] = min(confidence) if confidence else None
                result["words"] = len(confidence)
            except Exception as exc:
                result["error_type"] = type(exc).__name__
                result["error_message"] = str(exc)[:250]
            result["seconds"] = time.perf_counter() - start
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if index % 20 == 0:
                print(f"{index}/{len(records)} processed", flush=True)


if __name__ == "__main__":
    main()
