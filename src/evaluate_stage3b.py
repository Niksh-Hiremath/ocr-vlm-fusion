#!/usr/bin/env python3
"""Evaluate rich-context Qwen outputs with a frozen Stage 2 uncertainty trigger."""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def lcs_length(left, right):
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, 1):
            current.append(previous[j - 1] + 1 if a == b else max(current[-1], previous[j]))
        previous = current
    return previous[-1]


def metric(rows):
    exact = sum(row["reference"] == row["prediction"] for row in rows)
    edits = sum(edit_distance(row["reference"], row["prediction"]) for row in rows)
    chars = sum(len(row["reference"]) for row in rows)
    f1_values = []
    for row in rows:
        matches = lcs_length(row["reference"], row["prediction"])
        f1_values.append(2 * matches / max(len(row["reference"]) + len(row["prediction"]), 1))
    return {"n": len(rows), "exact_count": exact, "word_f1": exact / max(len(rows), 1),
            "char_f1": sum(f1_values) / max(len(f1_values), 1),
            "crr": 1 - edits / max(chars, 1), "character_edits": edits,
            "reference_chars": chars}


def load_choices(path):
    return {row["id"]: row for row in read_jsonl(path)}


def row_map(manifest_path, stage2_path, qwen_path):
    manifest = {row["id"]: row for row in read_jsonl(manifest_path)}
    stage2 = load_choices(stage2_path)
    qwen = load_choices(qwen_path)
    rows = []
    for identifier, item in manifest.items():
        ocr = normalize(stage2.get(identifier, {}).get("prediction", ""))
        qwen_row = qwen.get(identifier, {})
        qwen_text = normalize(qwen_row.get("prediction", ""))
        score = float(stage2.get(identifier, {}).get("selected_probability", 0.0) or 0.0)
        rows.append({"id": identifier, "language": item.get("language", "unknown"),
                     "reference": normalize(item.get("text", "")), "ocr": ocr,
                     "qwen": qwen_text, "score": score,
                     "qwen_available": bool(qwen_text) and not qwen_row.get("error_type")})
    return rows


def policy(rows, ids):
    selected = []
    for row in rows:
        use_qwen = row["id"] in ids and row["qwen_available"]
        prediction = row["qwen"] if use_qwen else row["ocr"]
        selected.append({"reference": row["reference"], "prediction": prediction,
                         "id": row["id"], "language": row["language"]})
    base = [{"reference": row["reference"], "prediction": row["ocr"],
             "id": row["id"], "language": row["language"]} for row in rows]
    called = sum(row["id"] in ids for row in rows)
    helped = hurt = neutral = 0
    for row in rows:
        if row["id"] not in ids:
            continue
        before = edit_distance(row["reference"], row["ocr"])
        after = edit_distance(row["reference"], row["qwen"]) if row["qwen_available"] else before
        helped += int(after < before)
        hurt += int(after > before)
        neutral += int(after == before)
    score = metric(selected)
    score.update({"vlm_calls": called, "call_fraction": called / max(len(rows), 1),
                  "helped": helped, "hurt": hurt, "neutral": neutral,
                  "ocr_only": metric(base)})
    return score, selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--train-stage2", type=Path, required=True)
    parser.add_argument("--dev-stage2", type=Path, required=True)
    parser.add_argument("--holdout-stage2", type=Path, required=True)
    parser.add_argument("--train-qwen", type=Path, required=True)
    parser.add_argument("--dev-qwen", type=Path, required=True)
    parser.add_argument("--holdout-qwen", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "train": row_map(args.train_manifest, args.train_stage2, args.train_qwen),
        "dev": row_map(args.dev_manifest, args.dev_stage2, args.dev_qwen),
        "holdout": row_map(args.holdout_manifest, args.holdout_stage2, args.holdout_qwen),
    }
    budgets = (0.10, 0.25, 0.50)
    summary = {"variant": "rich_multi_ocr_context", "stage2_selector": "stage2b_gbdt",
               "splits": {}, "dev_selected": {}}
    for split, rows in data.items():
        scores = sorted(row["score"] for row in rows)
        # Treat the all-Qwen reference as a real policy as well.  This keeps
        # its call count and helped/hurt/neutral accounting consistent with
        # the selective policies below.
        all_qwen_ids = {row["id"] for row in rows if row["qwen_available"]}
        qwen_all, _ = policy(rows, all_qwen_ids)
        split_summary = {"qwen_all": qwen_all,
                         "ocr_selector": metric([{"reference": r["reference"], "prediction": r["ocr"]} for r in rows]),
                         "policies": {}}
        for budget in budgets:
            count = max(1, math.ceil(len(rows) * budget))
            selected_ids = {row["id"] for row in sorted(rows, key=lambda r: (r["score"], r["id"]))[:count]}
            threshold = sorted(rows, key=lambda r: (r["score"], r["id"]))[count - 1]["score"]
            result, chosen_rows = policy(rows, selected_ids)
            result["budget"] = budget
            result["threshold"] = threshold
            split_summary["policies"][str(budget)] = result
            with (args.out_dir / f"{split}_budget_{int(budget*100)}.jsonl").open("w", encoding="utf-8") as stream:
                for row in chosen_rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if split == "dev":
                summary["dev_selected"][str(budget)] = {"threshold": threshold, "calls": result["vlm_calls"]}
        summary["splits"][split] = split_summary

    # Freeze each dev threshold and apply it to holdout; ties are resolved in
    # favour of the uncertainty trigger by using <=, as deployment would.
    holdout_rows = data["holdout"]
    for budget in budgets:
        threshold = summary["dev_selected"][str(budget)]["threshold"]
        ids = {row["id"] for row in holdout_rows if row["score"] <= threshold}
        result, chosen_rows = policy(holdout_rows, ids)
        result.update({"budget": budget, "dev_threshold": threshold})
        summary["splits"]["holdout"]["frozen_policies"] = summary["splits"]["holdout"].get("frozen_policies", {})
        summary["splits"]["holdout"]["frozen_policies"][str(budget)] = result
        with (args.out_dir / f"holdout_frozen_budget_{int(budget*100)}.jsonl").open("w", encoding="utf-8") as stream:
            for row in chosen_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
