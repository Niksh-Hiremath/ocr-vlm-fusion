"""Evaluate already-frozen OCR and VLM gates on a paired holdout.

No model is fit, checkpoint is selected, or call budget is tuned here.
Reference text is used only by the imported scoring helpers, never their
feature vectors. The OCR/VLM predictions must have been cached separately.
"""

import argparse
import json
from pathlib import Path

import joblib

from train_ocr_confidence import evaluate, make_data, parse_sources
from train_vlm_gain_gate import load, make_rows, system_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ocr", action="append", required=True)
    parser.add_argument("--vlm", type=Path, required=True)
    parser.add_argument("--ocr-checkpoint", type=Path, required=True)
    parser.add_argument("--gate-checkpoint", type=Path, required=True)
    parser.add_argument("--policy", choices=["learned_gain_gate", "all_low_ocr_confidence"],
                        required=True)
    parser.add_argument("--threshold", type=float, required=True,
                        help="Numeric cutoff frozen from development outputs")
    parser.add_argument("--development-budget", type=float, required=True,
                        help="Development call fraction used to choose the cutoff")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decisions-out", type=Path,
                        help="Optional per-crop audit; does not change the policy")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or not 0 <= args.development_budget <= 1:
        raise ValueError("Threshold and development budget must be in [0,1]")
    sources = parse_sources(args.ocr)
    ocr_checkpoint = joblib.load(args.ocr_checkpoint)
    gate_checkpoint = joblib.load(args.gate_checkpoint)
    engines = ocr_checkpoint["engines"]
    if set(sources) != set(engines) or set(engines) != set(gate_checkpoint["engines"]):
        raise ValueError("Checkpoint and input OCR engine names differ")
    features, labels, candidates, crops = make_data(args.manifest, sources, engines)
    ocr_probability = ocr_checkpoint["model"].predict_proba(
        ocr_checkpoint["scaler"].transform(features))[:, 1]
    ocr_metrics, choices = evaluate(labels, ocr_probability, candidates, crops)
    vlm = load(args.vlm)
    gate_features, _, meta = make_rows(args.manifest,
                                       {row["id"]: row for row in choices},
                                       vlm, sources, engines)
    if len(meta) != len(crops):
        raise ValueError(f"Incomplete VLM coverage: {len(meta)} of {len(crops)}")
    gain_probability = gate_checkpoint["model"].predict_proba(
        gate_checkpoint["scaler"].transform(gate_features))[:, 1]
    if args.policy == "learned_gain_gate":
        chosen = {i for i, value in enumerate(gain_probability)
                  if value >= args.threshold}
    else:
        chosen = {i for i, row in enumerate(meta)
                  if row["ocr_quality_probability"] <= args.threshold}
    by_language = {}
    for language in sorted({row["language"] for row in meta}):
        indices = [i for i, row in enumerate(meta) if row["language"] == language]
        subset = [meta[i] for i in indices]
        by_language[language] = {
            "ocr_only": system_score(subset, set()),
            "frozen_policy": system_score(
                subset, {j for j, i in enumerate(indices) if i in chosen}),
        }
    indian_indices = [i for i, row in enumerate(meta) if row["language"] != "english"]
    indian = [meta[i] for i in indian_indices]
    indian_chosen = {j for j, i in enumerate(indian_indices) if i in chosen}
    report = {"manifest": str(args.manifest), "n": len(meta),
              "ocr_engines": engines, "frozen_policy": args.policy,
              "frozen_threshold": args.threshold,
              "development_budget": args.development_budget,
              "ocr_checkpoint_epoch": ocr_checkpoint["best_epoch"],
              "gate_checkpoint_epoch": gate_checkpoint["best_epoch"],
              "ocr_only": system_score(meta, set()),
              "vlm_only": system_score(meta, set(range(len(meta)))),
              "frozen_result": system_score(meta, chosen),
              "indian_11_language_subset": {
                  "ocr_only": system_score(indian, set()),
                  "vlm_only": system_score(indian, set(range(len(indian)))),
                  "frozen_result": system_score(indian, indian_chosen)},
              "by_language": by_language,
              "ocr_selection_metrics": ocr_metrics}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.decisions_out:
        references = load(args.manifest)
        args.decisions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.decisions_out.open("w", encoding="utf-8") as stream:
            for i, row in enumerate(meta):
                audit = {"id": row["id"], "language": row["language"],
                         "reference": references[row["id"]]["text"],
                         "ocr_text": row["ocr_text"], "vlm_text": row["vlm_text"],
                         "vlm_called": i in chosen,
                         "final_text": row["vlm_text"] if i in chosen else row["ocr_text"],
                         "ocr_correctness_score": row["ocr_quality_probability"],
                         "vlm_gain_score": float(gain_probability[i])}
                stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("n", "ocr_engines", "frozen_policy", "frozen_threshold",
                       "ocr_only", "vlm_only", "frozen_result")}, indent=2))


if __name__ == "__main__":
    main()
