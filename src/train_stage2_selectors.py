#!/usr/bin/env python3
"""Train Stage 2 OCR candidate selectors with lightweight profiling.

The selectors use only inference-time features from the three cheap OCR
readers.  They never receive the reference transcription as a feature.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageStat


MODELS = ("indicphotoocr", "tesseract", "easyocr")
DISPLAY = {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract", "easyocr": "EasyOCR"}
FAMILIES = ("bengali", "devanagari", "gujarati", "gurmukhi", "kannada", "malayalam", "odia", "tamil", "telugu", "latin", "unknown")
FAMILY_MAP = {
    "assamese": "bengali", "bengali": "bengali", "hindi": "devanagari",
    "marathi": "devanagari", "english": "latin", "gujarati": "gujarati",
    "punjabi": "gurmukhi", "kannada": "kannada", "malayalam": "malayalam",
    "odia": "odia", "tamil": "tamil", "telugu": "telugu",
}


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
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def safe_confidence(row: dict) -> float:
    for key in ("confidence", "min_word_confidence"):
        try:
            value = float(row.get(key))
            if math.isfinite(value):
                return max(0.0, min(1.0, value))
        except (TypeError, ValueError):
            pass
    return -1.0


def image_features(path: str) -> list[float]:
    with Image.open(path) as image:
        width, height = image.size
        gray = image.convert("L")
        gray.thumbnail((384, 384))
        stats = ImageStat.Stat(gray)
        edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES))
    return [math.log1p(width), math.log1p(height), width / max(height, 1),
            stats.mean[0] / 255, stats.stddev[0] / 128, edges.stddev[0] / 128]


def text_features(text: str) -> list[float]:
    length = max(len(text), 1)
    return [math.log1p(len(text)), float(not text),
            sum(ch.isalpha() for ch in text) / length,
            sum(ch.isascii() and ch.isalpha() for ch in text) / length,
            sum(ch.isdigit() for ch in text) / length,
            sum(ch.isspace() for ch in text) / length,
            len(set(text)) / length]


def load_sources(paths: dict[str, Path]) -> dict[str, dict[str, dict]]:
    output = {}
    for model, path in paths.items():
        output[model] = {row["id"]: row for row in read_jsonl(path)}
    return output


def make_groups(manifest_path: Path, sources: dict[str, dict[str, dict]]):
    manifest = list(read_jsonl(manifest_path))
    groups = []
    image_cache = {}
    for item in manifest:
        candidates = []
        base_route = "unknown"
        indic = sources.get("indicphotoocr", {}).get(item["id"], {})
        predicted = str(indic.get("predicted_language", "")).lower()
        base_route = FAMILY_MAP.get(predicted, "unknown")
        for model in MODELS:
            record = sources.get(model, {}).get(item["id"])
            if not record or record.get("error") or record.get("error_type"):
                continue
            text = normalize(record.get("prediction", ""))
            if not text:
                continue
            candidates.append({"model": model, "text": text, "confidence": safe_confidence(record)})
        if item["path"] not in image_cache:
            image_cache[item["path"]] = image_features(item["path"])
        texts = [candidate["text"] for candidate in candidates]
        for candidate in candidates:
            distances = [edit_distance(candidate["text"], other) / max(len(candidate["text"]), len(other), 1)
                         for other in texts if other != candidate["text"]]
            candidate["features"] = [
                *[float(candidate["model"] == model) for model in MODELS],
                *[float(base_route == family) for family in FAMILIES],
                *image_cache[item["path"]],
                *text_features(candidate["text"]),
                candidate["confidence"],
                float(len(candidates)),
                float(sum(other == candidate["text"] for other in texts)),
                min(distances) if distances else 0.0,
                sum(distances) / len(distances) if distances else 0.0,
            ]
        groups.append({"id": item["id"], "language": item.get("language", "unknown"),
                       "source_group": item.get("source_group", item["id"]),
                       "reference": normalize(item.get("text", "")),
                       "candidates": candidates})
    return groups


def flatten(groups):
    vectors, targets, positions = [], [], []
    for group_index, group in enumerate(groups):
        for candidate_index, candidate in enumerate(group["candidates"]):
            vectors.append(candidate["features"])
            targets.append(int(candidate["text"] == group["reference"]))
            positions.append((group_index, candidate_index))
    return np.asarray(vectors, dtype=np.float32), np.asarray(targets, dtype=np.int64), positions


def rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return peak


def sigmoid(values):
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def log_loss_value(targets, probabilities):
    probabilities = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(targets * np.log(probabilities) +
                          (1.0 - targets) * np.log(1.0 - probabilities)))


def fit_scaler(values):
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return mean, scale


def scale(values, scaler):
    mean, standard_deviation = scaler
    return (values - mean) / standard_deviation


def logistic_predict(model, values):
    return sigmoid(values @ model["weights"] + model["bias"])


def score_groups(groups, probabilities):
    chosen = {}
    offset = 0
    for index, group in enumerate(groups):
        count = len(group["candidates"])
        if count:
            local = probabilities[offset:offset + count]
            selected = int(np.argmax(local))
            candidate = group["candidates"][selected]
            chosen[group["id"]] = {"id": group["id"], "prediction": candidate["text"],
                                    "selected_model": candidate["model"],
                                    "selected_probability": float(local[selected]),
                                    "candidate_count": count}
        else:
            chosen[group["id"]] = {"id": group["id"], "prediction": "",
                                    "selected_model": None, "selected_probability": 0.0,
                                    "candidate_count": 0}
        offset += count
    return chosen


def metrics(groups, choices):
    rows = []
    for group in groups:
        prediction = normalize(choices[group["id"]].get("prediction", ""))
        reference = group["reference"]
        edits = edit_distance(reference, prediction)
        rows.append({"id": group["id"], "language": group["language"], "reference": reference,
                     "prediction": prediction, "exact": int(reference == prediction),
                     "edits": edits, "chars": len(reference),
                     "selected_model": choices[group["id"]].get("selected_model"),
                     "selected_probability": choices[group["id"]].get("selected_probability", 0.0)})
    chars = sum(row["chars"] for row in rows)
    edits = sum(row["edits"] for row in rows)
    return {"n": len(rows), "exact_count": sum(row["exact"] for row in rows),
            "exact_wrr": sum(row["exact"] for row in rows) / max(len(rows), 1),
            "crr": 1 - edits / max(chars, 1), "character_edits": edits,
            "reference_chars": chars, "rows": rows}


def train_logistic(X_train, y_train, train_groups, X_dev, dev_groups, out_dir, seed):
    scaler = fit_scaler(X_train)
    train_scaled, dev_scaled = scale(X_train, scaler), scale(X_dev, scaler)
    model = {"weights": np.zeros(X_train.shape[1], dtype=np.float64), "bias": 0.0}
    history = []
    best_loss = float("inf")
    best_epoch = 1
    for epoch in range(1, 41):
        start = time.perf_counter()
        order = np.random.default_rng(seed + epoch).permutation(len(X_train))
        for index in order:
            probability = float(sigmoid(train_scaled[index] @ model["weights"] + model["bias"]))
            error = probability - float(y_train[index])
            model["weights"] -= 0.015 * (error * train_scaled[index] + 1e-3 * model["weights"])
            model["bias"] -= 0.015 * error
        train_prob = logistic_predict(model, train_scaled)
        dev_prob = logistic_predict(model, dev_scaled)
        dev_choice = score_groups(dev_groups, dev_prob)
        dev_metric = metrics(dev_groups, dev_choice)
        entry = {"epoch": epoch, "train_log_loss": log_loss_value(y_train, train_prob),
                 "dev_log_loss": log_loss_value(np.asarray(flatten(dev_groups)[1]), dev_prob),
                 "dev_wrr": dev_metric["exact_wrr"], "epoch_seconds": time.perf_counter() - start,
                 "ram_mb": rss_mb()}
        history.append(entry)
        if entry["dev_log_loss"] < best_loss:
            best_loss, best_epoch = entry["dev_log_loss"], epoch
            best_model = {"weights": model["weights"].copy(), "bias": model["bias"]}
            np.savez(out_dir / "best.npz", weights=best_model["weights"], bias=best_model["bias"])
    return {"model": best_model, "scaler": scaler}, history, best_epoch


def train_gbdt(X_train, y_train, train_groups, X_dev, dev_groups, out_dir, seed):
    """A dependency-free gradient-boosted decision-stump selector."""
    base = float(np.clip(y_train.mean(), 1e-4, 1.0 - 1e-4))
    base_score = float(np.log(base / (1.0 - base)))
    model = {"base_score": base_score, "learning_rate": 0.05, "stumps": []}
    scores_train = np.full(len(X_train), base_score, dtype=np.float64)
    scores_dev = np.full(len(X_dev), base_score, dtype=np.float64)
    history = []
    best_loss = float("inf")
    best_model = None
    rng = np.random.default_rng(seed)
    for stage in range(1, 101):
        start = time.perf_counter()
        residual = y_train - sigmoid(scores_train)
        best = None
        features = rng.choice(X_train.shape[1], size=min(X_train.shape[1], 48), replace=False)
        for feature in features:
            values = X_train[:, feature]
            thresholds = np.unique(np.quantile(values, np.linspace(0.1, 0.9, 9)))
            for threshold in thresholds:
                left = values <= threshold
                if not left.any() or left.all():
                    continue
                left_value = float(residual[left].mean())
                right_value = float(residual[~left].mean())
                error = float(((residual[left] - left_value) ** 2).sum() +
                              ((residual[~left] - right_value) ** 2).sum())
                if best is None or error < best[0]:
                    best = (error, int(feature), float(threshold), left_value, right_value)
        if best is None:
            break
        _, feature, threshold, left_value, right_value = best
        model["stumps"].append([feature, threshold, left_value, right_value])
        scores_train += model["learning_rate"] * np.where(X_train[:, feature] <= threshold, left_value, right_value)
        scores_dev += model["learning_rate"] * np.where(X_dev[:, feature] <= threshold, left_value, right_value)
        train_prob = sigmoid(scores_train)
        dev_prob = sigmoid(scores_dev)
        dev_choice = score_groups(dev_groups, dev_prob)
        dev_metric = metrics(dev_groups, dev_choice)
        entry = {"epoch": stage, "train_log_loss": log_loss_value(y_train, train_prob),
                 "dev_log_loss": log_loss_value(np.asarray(flatten(dev_groups)[1]), dev_prob),
                 "dev_wrr": dev_metric["exact_wrr"], "epoch_seconds": time.perf_counter() - start,
                 "ram_mb": rss_mb()}
        history.append(entry)
        if entry["dev_log_loss"] < best_loss:
            best_loss = entry["dev_log_loss"]
            best_model = {"base_score": model["base_score"], "learning_rate": model["learning_rate"],
                          "stumps": [list(stump) for stump in model["stumps"]]}
            (out_dir / "best.json").write_text(json.dumps(best_model), encoding="utf-8")
    return {"model": best_model}, history, len(best_model["stumps"])


def gbdt_predict(model, values):
    scores = np.full(len(values), model["base_score"], dtype=np.float64)
    for feature, threshold, left_value, right_value in model["stumps"]:
        scores += model["learning_rate"] * np.where(values[:, int(feature)] <= threshold,
                                                      left_value, right_value)
    return sigmoid(scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--train-ocr", action="append", required=True)
    parser.add_argument("--dev-ocr", action="append", required=True)
    parser.add_argument("--holdout-ocr", action="append", required=True)
    parser.add_argument("--model", choices=["logistic", "gbdt"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.perf_counter()
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    def parse(items):
        return {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in items}
    train_groups = make_groups(args.train_manifest, load_sources(parse(args.train_ocr)))
    dev_groups = make_groups(args.dev_manifest, load_sources(parse(args.dev_ocr)))
    holdout_groups = make_groups(args.holdout_manifest, load_sources(parse(args.holdout_ocr)))
    X_train, y_train, _ = flatten(train_groups)
    X_dev, y_dev, _ = flatten(dev_groups)
    X_holdout, y_holdout, _ = flatten(holdout_groups)
    if args.model == "logistic":
        fit, history, best_epoch = train_logistic(X_train, y_train, train_groups, X_dev, dev_groups, args.out_dir, args.seed)
        train_prob = logistic_predict(fit["model"], scale(X_train, fit["scaler"]))
        dev_prob = logistic_predict(fit["model"], scale(X_dev, fit["scaler"]))
        holdout_prob = logistic_predict(fit["model"], scale(X_holdout, fit["scaler"]))
    else:
        fit, history, best_epoch = train_gbdt(X_train, y_train, train_groups, X_dev, dev_groups, args.out_dir, args.seed)
        train_prob = gbdt_predict(fit["model"], X_train)
        dev_prob = gbdt_predict(fit["model"], X_dev)
        holdout_prob = gbdt_predict(fit["model"], X_holdout)
    train_choice = score_groups(train_groups, train_prob)
    dev_choice = score_groups(dev_groups, dev_prob)
    holdout_choice = score_groups(holdout_groups, holdout_prob)
    for name, groups, choices in (("train", train_groups, train_choice), ("dev", dev_groups, dev_choice), ("holdout", holdout_groups, holdout_choice)):
        with (args.out_dir / f"{name}_predictions.jsonl").open("w", encoding="utf-8") as stream:
            for group in groups:
                stream.write(json.dumps(choices[group["id"]], ensure_ascii=False) + "\n")
        (args.out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics(groups, choices), ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.out_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    profile = {"model": args.model, "total_seconds": time.perf_counter() - started,
               "best_epoch_or_stage": best_epoch, "train_candidates": len(X_train),
               "dev_candidates": len(X_dev), "holdout_candidates": len(X_holdout),
               "peak_ram_mb": rss_mb(), "gpu": False}
    (args.out_dir / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps({"model": args.model, "best_epoch_or_stage": best_epoch,
        "train": metrics(train_groups, train_choice), "dev": metrics(dev_groups, dev_choice),
        "holdout": metrics(holdout_groups, holdout_choice), "profile": profile}, indent=2), encoding="utf-8")
    print(json.dumps({"model": args.model, "out_dir": str(args.out_dir), "profile": profile}, indent=2), flush=True)


if __name__ == "__main__":
    main()
