"""Train a selective VLM gate from cached, source-disjoint paired outputs.

The target is whether the VLM has fewer character edits than the chosen OCR.
Inputs use only OCR outputs, image properties, and the first-stage quality
estimate available before the VLM call. Reference text is scoring-only.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageFilter, ImageStat
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from score import edit_distance, normalize, read_jsonl


def load(path):
    return {row["id"]: row for row in read_jsonl(path)}


def parse_sources(items):
    sources = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep:
            raise ValueError("OCR sources must be ENGINE=PATH")
        sources[name] = {key: row for key, row in load(Path(path)).items()
                         if not row.get("error_type")}
    return sources


def safe_conf(row):
    try:
        value = float(row.get("confidence"))
        return max(0, min(1, value)) if math.isfinite(value) else -1.0
    except (ValueError, TypeError):
        return -1.0


def image_features(path):
    with Image.open(path) as image:
        width, height = image.size
        gray = image.convert("L")
        gray.thumbnail((384, 384))
        stats = ImageStat.Stat(gray)
        edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES))
    return [math.log1p(width), math.log1p(height), width / max(height, 1),
            stats.mean[0] / 255, stats.stddev[0] / 128, edges.stddev[0] / 128]


def make_rows(manifest, choices, vlm, sources, engines):
    vectors, targets, meta = [], [], []
    for item in read_jsonl(manifest):
        identifier = item["id"]
        if identifier not in choices or identifier not in vlm:
            continue
        choice = choices[identifier]
        ocr_text = normalize(choice.get("prediction", ""))
        vlm_text = normalize(vlm[identifier].get("prediction", ""))
        reference = normalize(item["text"])
        available = {name: sources[name][identifier] for name in engines
                     if identifier in sources[name]}
        texts = {name: normalize(row.get("prediction", ""))
                 for name, row in available.items()}
        distances = [edit_distance(ocr_text, text) / max(len(ocr_text), len(text), 1)
                     for name, text in texts.items() if name != choice["engine"]]
        length = max(len(ocr_text), 1)
        vector = image_features(item["path"]) + [
            *[float(choice["engine"] == name) for name in engines],
            float(choice.get("chosen_probability", -1)),
            math.log1p(len(ocr_text)), float(not ocr_text),
            sum(ch.isascii() and ch.isalpha() for ch in ocr_text) / length,
            sum(ch.isupper() for ch in ocr_text) / length,
            sum(ch.isdigit() for ch in ocr_text) / length,
            min(distances) if distances else 0.0,
            sum(distances) / len(distances) if distances else 0.0,
            float(len(available)),
            *[safe_conf(available[name]) if name in available else -1.0
              for name in engines],
        ]
        ocr_edits = edit_distance(reference, ocr_text)
        vlm_edits = edit_distance(reference, vlm_text)
        vectors.append(vector)
        targets.append(int(vlm_edits < ocr_edits))
        meta.append({"id": identifier, "language": item["language"],
                     "ocr_text": ocr_text, "vlm_text": vlm_text,
                     "ocr_edits": ocr_edits, "vlm_edits": vlm_edits,
                     "reference_chars": len(reference),
                     "ocr_exact": int(ocr_text == reference),
                     "vlm_exact": int(vlm_text == reference),
                     "ocr_quality_probability": float(choice.get("chosen_probability", -1)),
                     "vlm_failed": bool(vlm[identifier].get("error_type") or not vlm_text),
                     "vlm_seconds": float(vlm[identifier].get("seconds", 0))})
    return np.asarray(vectors, dtype=np.float32), np.asarray(targets), meta


def system_score(meta, selected):
    edits = sum((row["vlm_edits"] if i in selected else row["ocr_edits"])
                for i, row in enumerate(meta))
    exact = sum((row["vlm_exact"] if i in selected else row["ocr_exact"])
                for i, row in enumerate(meta))
    chars = sum(row["reference_chars"] for row in meta)
    return {"crops": len(meta), "exact_count": exact,
            "reference_chars_total": chars, "character_edits_total": edits,
            "exact_wrr": exact / len(meta),
            "pooled_crr": max(0, 1 - edits / max(chars, 1)),
            "vlm_calls": len(selected),
            "vlm_call_fraction": len(selected) / len(meta),
            "added_vlm_seconds_total": sum(meta[i]["vlm_seconds"] for i in selected),
            "helped": sum(meta[i]["vlm_edits"] < meta[i]["ocr_edits"] for i in selected),
            "hurt": sum(meta[i]["vlm_edits"] > meta[i]["ocr_edits"] for i in selected)}


def policy_scores(meta, probability):
    report = {"ocr_only": system_score(meta, set()),
              "vlm_only": system_score(meta, set(range(len(meta)))),
              "oracle_best_cer": system_score(meta, {i for i, row in enumerate(meta)
                                                    if row["vlm_edits"] < row["ocr_edits"]}),
              "budgets": {}}
    for fraction in (0.1, 0.25, 0.5):
        count = round(fraction * len(meta))
        learned = set(np.argsort(-probability)[:count].tolist())
        low_ocr = set(sorted(range(len(meta)),
                             key=lambda i: meta[i]["ocr_quality_probability"])[:count])
        report["budgets"][str(fraction)] = {
            "learned_gain_gate": system_score(meta, learned),
            "all_low_ocr_confidence": system_score(meta, low_ocr)}
        if fraction == 0.25:
            by_language = {}
            for language in sorted({row["language"] for row in meta}):
                indices = [i for i, row in enumerate(meta) if row["language"] == language]
                subset = [meta[i] for i in indices]
                by_language[language] = {
                    "ocr_only": system_score(subset, set()),
                    "vlm_only": system_score(subset, set(range(len(subset)))),
                    "learned_gain_gate": system_score(
                        subset, {j for j, i in enumerate(indices) if i in learned}),
                    "all_low_ocr_confidence": system_score(
                        subset, {j for j, i in enumerate(indices) if i in low_ocr}),
                }
            report["by_language_at_25pct"] = by_language
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--train-choices", type=Path, required=True)
    parser.add_argument("--dev-choices", type=Path, required=True)
    parser.add_argument("--train-vlm", type=Path, required=True)
    parser.add_argument("--dev-vlm", type=Path, required=True)
    parser.add_argument("--train-ocr", action="append", required=True)
    parser.add_argument("--dev-ocr", action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    start = time.perf_counter()
    train_sources = parse_sources(args.train_ocr)
    dev_sources = parse_sources(args.dev_ocr)
    engines = sorted(train_sources)
    if engines != sorted(dev_sources):
        raise ValueError("Train/dev OCR engines differ")
    X_train, y_train, train_meta = make_rows(args.train_manifest,
        load(args.train_choices), load(args.train_vlm), train_sources, engines)
    X_dev, y_dev, dev_meta = make_rows(args.dev_manifest,
        load(args.dev_choices), load(args.dev_vlm), dev_sources, engines)
    if not len(X_train) or not len(X_dev) or len(set(y_train)) < 2:
        raise ValueError("Need paired OCR/VLM rows and both gain classes")
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_dev = scaler.transform(X_dev)
    # The gain event is rare. Unweighted log loss keeps its probabilities
    # meaningful; class balancing made the earlier gate badly overconfident.
    model = SGDClassifier(loss="log_loss", alpha=1e-3,
                          learning_rate="constant", eta0=0.01,
                          random_state=args.seed, average=True)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")
    stale = 0
    for epoch in range(1, args.epochs + 1):
        order = np.random.permutation(len(X_train))
        model.partial_fit(X_train[order], y_train[order], classes=np.array([0, 1]))
        p_train = np.clip(model.predict_proba(X_train)[:, 1], 1e-6, 1-1e-6)
        p_dev = np.clip(model.predict_proba(X_dev)[:, 1], 1e-6, 1-1e-6)
        entry = {"epoch": epoch,
                 "train_log_loss": float(log_loss(y_train, p_train, labels=[0, 1])),
                 "dev_log_loss": float(log_loss(y_dev, p_dev, labels=[0, 1])),
                 "dev_brier": float(brier_score_loss(y_dev, p_dev)),
                 "dev_auc": float(roc_auc_score(y_dev, p_dev)) if len(set(y_dev)) > 1 else None,
                 "dev_10pct_wrr": policy_scores(dev_meta, p_dev)["budgets"]["0.1"]["learned_gain_gate"]["exact_wrr"],
                 "seconds_elapsed": time.perf_counter() - start}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if entry["dev_log_loss"] < best_loss - 1e-5:
            best_loss = entry["dev_log_loss"]
            stale = 0
            joblib.dump({"model": model, "scaler": scaler, "engines": engines,
                         "best_epoch": epoch}, args.out_dir / "best.joblib")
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
    probability = best["model"].predict_proba(X_dev)[:, 1]
    report = {"train_pairs": len(train_meta), "dev_pairs": len(dev_meta),
              "train_improvement_rate": float(y_train.mean()),
              "dev_improvement_rate": float(y_dev.mean()),
              "optimizer": {"loss": "unweighted_log_loss", "learning_rate": "constant",
                            "eta0": 0.01, "alpha": 0.001},
              "best_epoch": best["best_epoch"],
              "total_training_seconds": time.perf_counter() - start,
              "policies": policy_scores(dev_meta, probability)}
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "dev_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row, prob in zip(dev_meta, probability):
            stream.write(json.dumps({**row, "predicted_gain_probability": float(prob)},
                                    ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
