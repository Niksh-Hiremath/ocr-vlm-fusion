"""Train an epoch-logged OCR correctness model on inference-time features.

This first stage chooses among available OCR outputs and estimates when all
are likely wrong. It deliberately does not claim that a VLM will help; that
requires paired VLM labels in a later gate. No reference language/text enters
features. The reference is used only to make training/evaluation labels.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageFilter, ImageStat
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from score import edit_distance, normalize, read_jsonl


def parse_sources(items):
    sources = {}
    for item in items:
        engine, separator, filename = item.partition("=")
        if not separator or not engine or not filename:
            raise ValueError(f"Expected ENGINE=PATH, got {item}")
        sources[engine] = {row["id"]: row for row in read_jsonl(Path(filename))
                           if not row.get("error_type")}
    return sources


def safe_confidence(row):
    try:
        value = float(row.get("confidence"))
        return min(1.0, max(0.0, value)) if math.isfinite(value) else -1.0
    except (TypeError, ValueError):
        return -1.0


def script_family(text):
    # Dominant Unicode block, not a language classifier.
    ranges = {"latin": (0x0041, 0x024F), "bengali": (0x0980, 0x09FF),
              "devanagari": (0x0900, 0x097F), "gujarati": (0x0A80, 0x0AFF),
              "gurmukhi": (0x0A00, 0x0A7F), "odia": (0x0B00, 0x0B7F),
              "tamil": (0x0B80, 0x0BFF), "telugu": (0x0C00, 0x0C7F),
              "kannada": (0x0C80, 0x0CFF), "malayalam": (0x0D00, 0x0D7F)}
    counts = {key: sum(lo <= ord(ch) <= hi for ch in text)
              for key, (lo, hi) in ranges.items()}
    family = max(counts, key=counts.get)
    return family if counts[family] else "none"


def image_features(path):
    with Image.open(path) as source:
        width, height = source.size
        gray = source.convert("L")
        gray.thumbnail((384, 384))
        stats = ImageStat.Stat(gray)
        edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES))
    return [math.log1p(width), math.log1p(height), width / max(height, 1),
            stats.mean[0] / 255, stats.stddev[0] / 128,
            edges.stddev[0] / 128]


def make_data(manifest, sources, engines):
    vectors, labels, candidate_meta, crop_meta = [], [], [], []
    for item in read_jsonl(manifest):
        identifier = item["id"]
        present = {engine: sources[engine][identifier] for engine in engines
                   if identifier in sources[engine]}
        if not present:
            continue
        texts = {engine: normalize(row.get("prediction", ""))
                 for engine, row in present.items()}
        reference = normalize(item["text"])
        image = image_features(item["path"])
        start = len(vectors)
        for engine, row in present.items():
            text = texts[engine]
            others = [other for name, other in texts.items() if name != engine]
            distances = [edit_distance(text, other) / max(len(text), len(other), 1)
                         for other in others]
            same_script = [script_family(text) == script_family(other)
                           for other in others]
            length = max(len(text), 1)
            vector = image + [
                *[float(engine == name) for name in engines],
                safe_confidence(row), float(safe_confidence(row) < 0),
                math.log1p(len(text)), float(not text),
                sum(ch.isascii() and ch.isalpha() for ch in text) / length,
                sum(ch.isupper() for ch in text) / length,
                sum(ch.isdigit() for ch in text) / length,
                min(distances) if distances else 0.0,
                sum(distances) / len(distances) if distances else 0.0,
                sum(same_script) / len(same_script) if same_script else 0.0,
                float(len(others)),
            ]
            vectors.append(vector)
            labels.append(int(text == reference))
            candidate_meta.append({"id": identifier, "engine": engine,
                                   "prediction": text,
                                   "confidence": safe_confidence(row),
                                   "exact": int(text == reference),
                                   "character_edits": edit_distance(reference, text),
                                   "reference_chars": len(reference)})
        crop_meta.append({"id": identifier, "language": item["language"],
                          "source_group": item["source_group"],
                          "start": start, "stop": len(vectors)})
    return np.asarray(vectors, dtype=np.float32), np.asarray(labels), candidate_meta, crop_meta


def evaluate(y, probability, candidate_meta, crop_meta):
    chosen = []
    for crop in crop_meta:
        index = max(range(crop["start"], crop["stop"]), key=lambda i: probability[i])
        chosen.append({"id": crop["id"], "language": crop["language"],
                       "engine": candidate_meta[index]["engine"],
                       "prediction": candidate_meta[index]["prediction"],
                       "exact": candidate_meta[index]["exact"],
                       "character_edits": candidate_meta[index]["character_edits"],
                       "reference_chars": candidate_meta[index]["reference_chars"],
                       "chosen_probability": float(probability[index]),
                       "all_low_probability": float(max(probability[crop["start"]:crop["stop"]]))})
    total_chars = sum(row["reference_chars"] for row in chosen)
    total_edits = sum(row["character_edits"] for row in chosen)
    result = {"candidate_brier": float(brier_score_loss(y, probability)),
              "candidate_log_loss": float(log_loss(y, probability, labels=[0, 1])),
              "candidate_auc": float(roc_auc_score(y, probability)) if len(set(y)) > 1 else None,
              "chosen_brier": float(brier_score_loss(
                  [row["exact"] for row in chosen],
                  [row["chosen_probability"] for row in chosen])),
              "chosen_auc": float(roc_auc_score(
                  [row["exact"] for row in chosen],
                  [row["chosen_probability"] for row in chosen]))
              if len({row["exact"] for row in chosen}) > 1 else None,
              "selected_ocr_wrr": sum(row["exact"] for row in chosen) / len(chosen),
              "selected_ocr_pooled_crr": max(0.0, 1 - total_edits / max(total_chars, 1)),
              "by_language": {}, "error_capture_at_low_probability": {}}
    for language in sorted({row["language"] for row in chosen}):
        subset = [row for row in chosen if row["language"] == language]
        result["by_language"][language] = {"n": len(subset),
                                          "exact_wrr": sum(r["exact"] for r in subset) / len(subset)}
    order = sorted(chosen, key=lambda row: row["all_low_probability"])
    errors = sum(not row["exact"] for row in chosen)
    for fraction in (0.1, 0.25, 0.5):
        selected = order[:round(fraction * len(order))]
        result["error_capture_at_low_probability"][str(fraction)] = {
            "crops": len(selected),
            "selected_error_rate": sum(not r["exact"] for r in selected) / max(len(selected), 1),
            "fraction_of_all_ocr_errors": sum(not r["exact"] for r in selected) / max(errors, 1)}
    return result, chosen


def crossfit_train_probabilities(X, y, crop_meta, best_epoch, seed):
    """Predict each training crop from a model fitted on other source images."""
    groups = np.empty(len(X), dtype=object)
    for crop in crop_meta:
        groups[crop["start"]:crop["stop"]] = crop["source_group"]
    out = np.full(len(X), np.nan)
    splitter = GroupKFold(n_splits=5)
    for fold, (fit, held) in enumerate(splitter.split(X, y, groups), 1):
        fold_scaler = StandardScaler().fit(X[fit])
        X_fit = fold_scaler.transform(X[fit])
        X_held = fold_scaler.transform(X[held])
        learner = SGDClassifier(loss="log_loss", alpha=1e-4,
                                learning_rate="optimal", random_state=seed + fold,
                                average=True)
        positive = max(int(sum(y[fit])), 1)
        negative = max(int(sum(y[fit] == 0)), 1)
        weights = np.where(y[fit] == 1, len(fit)/(2*positive),
                           len(fit)/(2*negative))
        randomizer = np.random.default_rng(seed + fold)
        for _ in range(best_epoch):
            order = randomizer.permutation(len(fit))
            learner.partial_fit(X_fit[order], y[fit][order],
                                classes=np.array([0, 1]),
                                sample_weight=weights[order])
        out[held] = learner.predict_proba(X_held)[:, 1]
    if not np.isfinite(out).all():
        raise ValueError("Cross-fitted probabilities are incomplete")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-ocr", action="append", required=True)
    parser.add_argument("--dev-ocr", action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    train_sources = parse_sources(args.train_ocr)
    dev_sources = parse_sources(args.dev_ocr)
    engines = sorted(train_sources)
    if engines != sorted(dev_sources):
        raise ValueError("Train and dev must use the same OCR engine names")
    start = time.perf_counter()
    X_train, y_train, train_meta, train_crops = make_data(args.train_manifest, train_sources, engines)
    X_dev, y_dev, dev_meta, dev_crops = make_data(args.dev_manifest, dev_sources, engines)
    if not len(X_train) or not len(X_dev):
        raise ValueError("No paired OCR rows")
    X_train_raw = X_train.copy()
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_dev = scaler.transform(X_dev)
    model = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="optimal",
                          random_state=args.seed, average=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    stale = 0
    history = []
    weights = np.where(y_train == 1, len(y_train)/(2*max(sum(y_train), 1)),
                       len(y_train)/(2*max(sum(y_train == 0), 1)))
    for epoch in range(1, args.epochs + 1):
        order = np.random.permutation(len(X_train))
        model.partial_fit(X_train[order], y_train[order], classes=np.array([0, 1]),
                          sample_weight=weights[order])
        train_prob = np.clip(model.predict_proba(X_train)[:, 1], 1e-6, 1 - 1e-6)
        dev_prob = np.clip(model.predict_proba(X_dev)[:, 1], 1e-6, 1 - 1e-6)
        train_loss = log_loss(y_train, train_prob, labels=[0, 1])
        dev_metrics, _ = evaluate(y_dev, dev_prob, dev_meta, dev_crops)
        entry = {"epoch": epoch, "train_log_loss": train_loss,
                 "dev_log_loss": dev_metrics["candidate_log_loss"],
                 "dev_brier": dev_metrics["candidate_brier"],
                 "dev_auc": dev_metrics["candidate_auc"],
                 "dev_selected_wrr": dev_metrics["selected_ocr_wrr"],
                 "seconds_elapsed": time.perf_counter() - start}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if entry["dev_log_loss"] < best_loss - 1e-5:
            best_loss = entry["dev_log_loss"]
            stale = 0
            joblib.dump({"model": model, "scaler": scaler, "engines": engines,
                         "best_epoch": epoch, "seed": args.seed}, args.out_dir / "best.joblib")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early_stopping_epoch={epoch}", flush=True)
                break
    with (args.out_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best = joblib.load(args.out_dir / "best.joblib")
    probability = np.clip(best["model"].predict_proba(X_dev)[:, 1], 1e-6, 1 - 1e-6)
    metrics, chosen = evaluate(y_dev, probability, dev_meta, dev_crops)
    baseline = {}
    for engine in engines:
        subset = [row for row in dev_meta if row["engine"] == engine]
        baseline[engine] = {"n": len(subset),
                            "exact_wrr": sum(row["exact"] for row in subset) / max(len(subset), 1),
                            "pooled_crr": max(0.0, 1 - sum(row["character_edits"] for row in subset)
                                              / max(sum(row["reference_chars"] for row in subset), 1))}
    oracle_edits = sum(min(dev_meta[i]["character_edits"]
                           for i in range(crop["start"], crop["stop"]))
                       for crop in dev_crops)
    oracle_exact = sum(any(dev_meta[i]["exact"]
                           for i in range(crop["start"], crop["stop"]))
                       for crop in dev_crops)
    total_reference_chars = sum(dev_meta[crop["start"]]["reference_chars"]
                                for crop in dev_crops)
    crossfit_start = time.perf_counter()
    train_probability = crossfit_train_probabilities(
        X_train_raw, y_train, train_crops, best["best_epoch"], args.seed)
    _, train_choices = evaluate(y_train, train_probability, train_meta, train_crops)
    crossfit_seconds = time.perf_counter() - crossfit_start
    report = {"train_candidates": len(X_train), "train_crops": len(train_crops),
              "dev_candidates": len(X_dev), "dev_crops": len(dev_crops),
              "engines": engines, "best_epoch": best["best_epoch"],
              "total_training_seconds": time.perf_counter() - start,
              "crossfit_seconds": crossfit_seconds,
              "dev_engine_baselines": baseline,
              "oracle_best_ocr_wrr": oracle_exact / len(dev_crops),
              "oracle_best_ocr_pooled_crr": max(0.0, 1 - oracle_edits / max(total_reference_chars, 1)),
              **metrics}
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "dev_choices.jsonl").open("w", encoding="utf-8") as stream:
        for row in chosen:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out_dir / "train_choices.jsonl").open("w", encoding="utf-8") as stream:
        for row in train_choices:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
