#!/usr/bin/env python3
"""Run frozen-Gemma and trained-selector OCR candidate voters.

The embedding model sees candidate strings only.  Stage 2c selects the
cosine medoid of the available OCR strings.  Stage 2d keeps the same frozen
Gemma embeddings but trains a small supervised selector on the training
split; the reference is used only as the training label, never as an
inference feature.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from transformers import AutoModel, AutoTokenizer


MODELS = ("indicphotoocr", "tesseract", "easyocr")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def normalize(value) -> str:
    import unicodedata
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def peak_ram_mb() -> float:
    current = psutil.Process().memory_info().rss / 1024**2
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return max(current, peak)


def parse_named(values):
    output = {}
    for value in values:
        model, path = value.split("=", 1)
        output[model] = Path(path)
    return output


def load_groups(manifest_path: Path, paths: dict[str, Path]):
    sources = {model: {row["id"]: row for row in read_jsonl(path)}
               for model, path in paths.items()}
    groups = []
    for item in read_jsonl(manifest_path):
        candidates = []
        for model in MODELS:
            row = sources.get(model, {}).get(item["id"])
            if not row or row.get("error") or row.get("error_type"):
                continue
            text = normalize(row.get("prediction", ""))
            if text:
                confidence = row.get("confidence", row.get("min_word_confidence", -1.0))
                try:
                    confidence = float(confidence)
                    confidence = max(0.0, min(1.0, confidence)) if math.isfinite(confidence) else -1.0
                except (TypeError, ValueError):
                    confidence = -1.0
                candidates.append({"model": model, "text": text, "confidence": confidence})
        groups.append({"id": item["id"], "language": item.get("language", "unknown"),
                       "reference": normalize(item.get("text", "")),
                       "candidates": candidates})
    return groups


def candidate_texts(groups):
    return [candidate["text"] for group in groups for candidate in group["candidates"]]


def embed_texts(texts, tokenizer, model, batch_size=32):
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            tokens = tokenizer(batch, padding=True, truncation=True, max_length=128,
                               return_tensors="pt").to(model.device)
            output = model(**tokens)
            hidden = output.last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=1)
            vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0) if vectors else np.zeros((0, 1), dtype=np.float32)


def split_vectors(groups, vectors):
    offset = 0
    for group in groups:
        count = len(group["candidates"])
        group["vectors"] = vectors[offset:offset + count]
        offset += count


def medoid_choice(group):
    candidates = group["candidates"]
    vectors = group["vectors"]
    if not candidates:
        return {"id": group["id"], "prediction": "", "selected_model": None,
                "selected_score": 0.0, "candidate_count": 0}
    if len(candidates) == 1:
        return {"id": group["id"], "prediction": candidates[0]["text"],
                "selected_model": candidates[0]["model"], "selected_score": 1.0,
                "candidate_count": 1}
    similarities = vectors @ vectors.T
    scores = (similarities.sum(axis=1) - 1.0) / (len(candidates) - 1)
    best = int(np.argmax(scores))
    chosen = candidates[best]
    return {"id": group["id"], "prediction": chosen["text"],
            "selected_model": chosen["model"], "selected_score": float(scores[best]),
            "candidate_count": len(candidates)}


def selector_features(groups):
    rows, labels, positions = [], [], []
    for gi, group in enumerate(groups):
        vectors = group["vectors"]
        for ci, candidate in enumerate(group["candidates"]):
            similarities = vectors[ci] @ vectors.T if len(vectors) else np.array([0.0])
            others = np.delete(similarities, ci) if len(similarities) > 1 else np.array([1.0])
            model_onehot = [float(candidate["model"] == model) for model in MODELS]
            meta = [candidate["confidence"], float(len(group["candidates"])),
                    float(similarities.sum() / max(len(similarities), 1)),
                    float(others.max()), float(others.mean()),
                    math.log1p(len(candidate["text"])),
                    sum(ch.isalpha() for ch in candidate["text"]) / max(len(candidate["text"]), 1)]
            rows.append(np.concatenate([vectors[ci], np.asarray(model_onehot + meta, dtype=np.float32)]))
            labels.append(int(candidate["text"] == group["reference"]))
            positions.append((gi, ci))
    return np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int64), positions


def selector_choice(groups, probabilities):
    output = {}
    offset = 0
    for group in groups:
        count = len(group["candidates"])
        if not count:
            output[group["id"]] = {"id": group["id"], "prediction": "", "selected_model": None,
                                     "selected_score": 0.0, "candidate_count": 0}
            continue
        local = probabilities[offset:offset + count]
        best = int(np.argmax(local))
        candidate = group["candidates"][best]
        output[group["id"]] = {"id": group["id"], "prediction": candidate["text"],
                                "selected_model": candidate["model"],
                                "selected_score": float(local[best]),
                                "candidate_count": count}
        offset += count
    return output


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def train_linear_selector(features, labels, epochs=80):
    weights = np.zeros(features.shape[1], dtype=np.float64)
    bias = 0.0
    for epoch in range(epochs):
        probabilities = sigmoid(features @ weights + bias)
        error = probabilities - labels
        weights -= 0.03 * ((error[:, None] * features).mean(axis=0) + 1e-3 * weights)
        bias -= 0.03 * float(error.mean())
    return weights, bias


def metrics(groups, choices):
    rows = []
    for group in groups:
        prediction = normalize(choices[group["id"]]["prediction"])
        reference = group["reference"]
        rows.append({"id": group["id"], "language": group["language"],
                     "exact": int(prediction == reference),
                     "edits": edit_distance(reference, prediction),
                     "chars": len(reference)})
    edits = sum(row["edits"] for row in rows)
    chars = sum(row["chars"] for row in rows)
    return {"n": len(rows), "exact_count": sum(row["exact"] for row in rows),
            "exact_wrr": sum(row["exact"] for row in rows) / max(len(rows), 1),
            "crr": 1.0 - edits / max(chars, 1), "character_edits": edits,
            "reference_chars": chars}


def write_choices(out_dir, name, groups, choices):
    with (out_dir / f"{name}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for group in groups:
            stream.write(json.dumps(choices[group["id"]], ensure_ascii=False) + "\n")
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics(groups, choices), indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--train-ocr", action="append", required=True)
    parser.add_argument("--dev-ocr", action="append", required=True)
    parser.add_argument("--holdout-ocr", action="append", required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--model", default="google/embeddinggemma-300m")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    started = time.perf_counter()
    args.out_root.mkdir(parents=True, exist_ok=True)
    groups_by_split = {
        "train": load_groups(args.train_manifest, parse_named(args.train_ocr)),
        "dev": load_groups(args.dev_manifest, parse_named(args.dev_ocr)),
        "holdout": load_groups(args.holdout_manifest, parse_named(args.holdout_ocr)),
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                      device_map="auto").eval()
    embedding_started = time.perf_counter()
    for groups in groups_by_split.values():
        texts = candidate_texts(groups)
        split_vectors(groups, embed_texts(texts, tokenizer, model, args.batch_size))
    embedding_seconds = time.perf_counter() - embedding_started

    medoid_root = args.out_root / "stage2c_frozen_gemma_medoid"
    medoid_root.mkdir(parents=True, exist_ok=True)
    medoid_choices = {}
    for split, groups in groups_by_split.items():
        choices = {group["id"]: medoid_choice(group) for group in groups}
        medoid_choices[split] = choices
        write_choices(medoid_root, split, groups, choices)

    train_x, train_y, _ = selector_features(groups_by_split["train"])
    dev_x, _, _ = selector_features(groups_by_split["dev"])
    holdout_x, _, _ = selector_features(groups_by_split["holdout"])
    fit_started = time.perf_counter()
    selector_weights, selector_bias = train_linear_selector(train_x, train_y)
    fit_seconds = time.perf_counter() - fit_started
    selector_root = args.out_root / "stage2d_trained_gemma_selector"
    selector_root.mkdir(parents=True, exist_ok=True)
    np.savez(selector_root / "selector.npz", weights=selector_weights, bias=selector_bias)
    for split, groups, x in (("train", groups_by_split["train"], train_x),
                             ("dev", groups_by_split["dev"], dev_x),
                             ("holdout", groups_by_split["holdout"], holdout_x)):
        choices = selector_choice(groups, sigmoid(x @ selector_weights + selector_bias))
        write_choices(selector_root, split, groups, choices)

    profile = {"model": args.model, "device": str(model.device),
               "gpu": torch.cuda.is_available(),
               "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "total_seconds": time.perf_counter() - started,
               "embedding_seconds": embedding_seconds, "selector_fit_seconds": fit_seconds,
               "train_candidates": len(train_x), "dev_candidates": len(dev_x),
               "holdout_candidates": len(holdout_x), "peak_ram_mb": peak_ram_mb()}
    (args.out_root / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    summary = {"model": args.model, "profile": profile, "stage2c": {}, "stage2d": {}}
    for split, groups in groups_by_split.items():
        summary["stage2c"][split] = metrics(groups, medoid_choices[split])
        selector_path = selector_root / f"{split}_metrics.json"
        summary["stage2d"][split] = json.loads(selector_path.read_text(encoding="utf-8"))
    (args.out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
