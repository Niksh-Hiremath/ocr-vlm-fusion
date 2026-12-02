#!/usr/bin/env python3
"""Qwen3-VL arbitration with structured multi-OCR context.

The image remains authoritative.  OCR strings are supplied as noisy candidate
strings only; their confidence values are metadata, not truth labels and not
Qwen confidence scores.  The runner resumes safely from existing JSONL files.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import psutil
import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


MODELS = ("indicphotoocr", "tesseract", "easyocr")
DISPLAY = {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract", "easyocr": "EasyOCR"}
FAMILY = {
    "assamese": "Bengali script", "bengali": "Bengali script", "hindi": "Devanagari script",
    "marathi": "Devanagari script", "english": "Latin script", "gujarati": "Gujarati script",
    "punjabi": "Gurmukhi script", "kannada": "Kannada script", "malayalam": "Malayalam script",
    "odia": "Odia script", "tamil": "Tamil script", "telugu": "Telugu script",
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def normalize(value) -> str:
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def confidence(row):
    for key in ("confidence", "min_word_confidence"):
        try:
            value = float(row.get(key))
            if 0 <= value <= 1:
                return value
        except (TypeError, ValueError):
            pass
    return None


def peak_ram_mb():
    current = psutil.Process().memory_info().rss / 1024**2
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return max(current, peak)


def wrong_draft(text: str) -> str:
    chars = list(text)
    return "".join(reversed(chars)) if len(chars) > 1 else text + "?"


def build_prompt(item, sources):
    rows = []
    texts = []
    for model in MODELS:
        row = sources.get(model, {}).get(item["id"])
        if not row or row.get("error") or row.get("error_type"):
            continue
        text = normalize(row.get("prediction", ""))
        if not text:
            continue
        conf = confidence(row)
        rows.append(f"- {DISPLAY[model]}: {json.dumps(text, ensure_ascii=False)}; "
                    f"reported OCR confidence: {conf:.3f}" if conf is not None else
                    f"- {DISPLAY[model]}: {json.dumps(text, ensure_ascii=False)}; reported OCR confidence: unavailable")
        texts.append(text)
    unique = len(set(texts))
    agreement = f"{len(texts)} OCR outputs, {unique} distinct candidate strings"
    candidate_block = "\n".join(rows) if rows else "(No OCR candidate was available.)"
    language = item.get("language", "unknown")
    script = FAMILY.get(language, "Indic or Latin script; infer from the image")
    return (
        "Transcribe the single text word visible in this cropped image exactly. "
        "The image is authoritative. The OCR entries below are noisy candidate strings and may be wrong; "
        "use them only to help inspect difficult characters, and correct them when the image disagrees. "
        "Return only the final transcription, with no explanation, quotes, or punctuation added.\n\n"
        f"Language label: {language}\nScript hint: {script}\nOCR agreement: {agreement}\n"
        f"OCR candidates:\n{candidate_block}"
    )


def run_split(args, manifest_path, ocr_paths, output_path, processor, model):
    items = list(read_jsonl(manifest_path))
    sources = {name: {row["id"]: row for row in read_jsonl(path)}
               for name, path in ocr_paths.items()}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = {row["id"] for row in read_jsonl(output_path)} if output_path.exists() else set()
    done = 0
    started = time.perf_counter()
    with output_path.open("a", encoding="utf-8") as stream:
        for index, item in enumerate(items, 1):
            if item["id"] in completed:
                done += 1
                continue
            one_started = time.perf_counter()
            result = {"id": item["id"], "prediction": "", "model": args.model,
                      "mode": "rich_multi_ocr_context", "max_new_tokens": args.max_new_tokens,
                      "min_height": args.min_height, "language": item.get("language"),
                      "transformers_version": transformers.__version__}
            try:
                prompt = build_prompt(item, sources)
                with Image.open(item["path"]) as source:
                    image = source.convert("RGB")
                source_size = image.size
                if args.min_height and image.height < args.min_height:
                    width = round(image.width * args.min_height / image.height)
                    image = image.resize((width, args.min_height), Image.Resampling.LANCZOS)
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
                inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                    tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                               do_sample=False)
                continuation = generated[:, inputs["input_ids"].shape[-1]:]
                result["prediction"] = processor.batch_decode(
                    continuation, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False)[0].strip()
                result["input_tokens"] = int(inputs["input_ids"].shape[-1])
                result["output_tokens"] = int(continuation.shape[-1])
                result["image_size"] = image.size
                result["source_size"] = source_size
            except Exception as error:
                result["error_type"] = type(error).__name__
                result["error_message"] = str(error)[:300]
            result["seconds"] = time.perf_counter() - one_started
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            done += 1
            print(f"{index}/{len(items)} {item['id']}: "
                  f"{'ok' if result['prediction'] else result.get('error_type', 'empty')}", flush=True)
    return {"n": len(items), "completed": done, "seconds": time.perf_counter() - started,
            "peak_ram_mb": peak_ram_mb()}


def run_anchor(args, manifest_path, out_root, processor, model):
    items = list(read_jsonl(manifest_path))
    conditions = (("correct_low", "correct", 0.10), ("correct_high", "correct", 0.99),
                  ("wrong_low", "wrong", 0.10), ("wrong_high", "wrong", 0.99))
    out_root.mkdir(parents=True, exist_ok=True)
    outputs = {name: out_root / f"{name}.jsonl" for name, _, _ in conditions}
    completed = {name: {row["id"] for row in read_jsonl(path)} if path.exists() else set()
                 for name, path in outputs.items()}
    streams = {name: path.open("a", encoding="utf-8") for name, path in outputs.items()}
    started = time.perf_counter()
    try:
        for index, item in enumerate(items, 1):
            truth = normalize(item.get("text", ""))
            for name, kind, confidence in conditions:
                if item["id"] in completed[name]:
                    continue
                draft = truth if kind == "correct" else wrong_draft(truth)
                prompt = ("Transcribe the text visible in this cropped image exactly. "
                          "An OCR system proposed the draft below. The draft and its confidence may be wrong. "
                          "Inspect the image yourself and correct the draft when needed. "
                          "Return only the final transcription, with no explanation.\n\n"
                          f"OCR draft: {json.dumps(draft, ensure_ascii=False)}\n"
                          f"Reported OCR confidence: {confidence:.2f}\n")
                result = {"id": item["id"], "condition": name, "draft": draft,
                          "reported_ocr_confidence": confidence, "model": args.model,
                          "prediction": ""}
                one_started = time.perf_counter()
                try:
                    with Image.open(item["path"]) as source:
                        image = source.convert("RGB")
                    if args.min_height and image.height < args.min_height:
                        width = round(image.width * args.min_height / image.height)
                        image = image.resize((width, args.min_height), Image.Resampling.LANCZOS)
                    messages = [{"role": "user", "content": [
                        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
                    inputs = processor.apply_chat_template(messages, add_generation_prompt=True,
                        tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                                   do_sample=False)
                    continuation = generated[:, inputs["input_ids"].shape[-1]:]
                    result["prediction"] = processor.batch_decode(
                        continuation, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)[0].strip()
                except Exception as error:
                    result["error_type"] = type(error).__name__
                    result["error_message"] = str(error)[:300]
                result["seconds"] = time.perf_counter() - one_started
                streams[name].write(json.dumps(result, ensure_ascii=False) + "\n")
                streams[name].flush()
                print(f"anchor {index}/{len(items)} {name}: "
                      f"{'ok' if result['prediction'] else result.get('error_type', 'empty')}", flush=True)
    finally:
        for stream in streams.values():
            stream.close()
    profile = {"n_items": len(items), "n_conditions": len(conditions),
               "total_calls": len(items) * len(conditions),
               "total_seconds": time.perf_counter() - started,
               "peak_ram_mb": peak_ram_mb()}
    (out_root / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--train-ocr", action="append", required=True)
    parser.add_argument("--dev-ocr", action="append", required=True)
    parser.add_argument("--holdout-ocr", action="append", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--min-height", type=int, default=224)
    parser.add_argument("--anchor-manifest", type=Path)
    parser.add_argument("--anchor-out-root", type=Path)
    args = parser.parse_args()

    def parse(values):
        return {value.split("=", 1)[0]: Path(value.split("=", 1)[1]) for value in values}

    args.out_root.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.bfloat16).eval()
    print(f"Loaded {args.model} on {torch.cuda.get_device_name(0)}", flush=True)
    started = time.perf_counter()
    split_profiles = {}
    for name, manifest, ocr in (
        ("train", args.train_manifest, parse(args.train_ocr)),
        ("dev", args.dev_manifest, parse(args.dev_ocr)),
        ("holdout", args.holdout_manifest, parse(args.holdout_ocr)),
    ):
        split_profiles[name] = run_split(args, manifest, ocr,
            args.out_root / f"qwen3-rich-context-router-{name}.jsonl", processor, model)
    anchor_profile = None
    if args.anchor_manifest and args.anchor_out_root:
        anchor_profile = run_anchor(args, args.anchor_manifest, args.anchor_out_root, processor, model)
    profile = {"model": args.model, "mode": "rich_multi_ocr_context", "gpu": True,
               "gpu_name": torch.cuda.get_device_name(0),
               "total_seconds": time.perf_counter() - started,
               "peak_ram_mb": peak_ram_mb(), "splits": split_profiles,
               "anchor": anchor_profile}
    (args.out_root / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(json.dumps(profile, indent=2), flush=True)


if __name__ == "__main__":
    main()
