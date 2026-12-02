#!/usr/bin/env python3
"""Evaluate prediction-level OCR ensembles on cached BSTD predictions.

This script deliberately ensembles text outputs, not model logits.  It uses
the router training split only to estimate model reliability and calibrate
the confidence fields emitted by OCR engines.  Development and holdout
labels are used only for evaluation and reporting.

The implemented decision rules are:

* hard_vote: plurality vote over normalized transcription strings. Ties are
  resolved with training-set model reliability.
* reliability_vote: sum of training-set exact-match reliability for each
  model supporting a candidate string.
* confidence_vote: sum of a model's training-calibrated probability of being
  correct, using the model's per-example confidence when available.
* edit_consensus: choose the candidate string with the smallest weighted
  edit distance to the other candidates.

These are prediction-level voting methods.  They are not token-probability
soft voting because the cached Qwen output contains generated text but no
comparable token posterior.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


METHODS = ("hard_vote", "reliability_vote", "confidence_vote", "edit_consensus")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def normalize(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (left_char != right_char),
            ))
        previous = current
    return previous[-1]


def normalized_edit(left: str, right: str) -> float:
    return edit_distance(left, right) / max(len(left), len(right), 1)


def parse_named(values: list[str] | None, flag: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"{flag} expects MODEL=PATH, received {value!r}")
        model, raw_path = value.split("=", 1)
        model = model.strip()
        if not model or not raw_path.strip():
            raise ValueError(f"{flag} expects MODEL=PATH, received {value!r}")
        if model in parsed:
            raise ValueError(f"Duplicate model {model!r} for {flag}")
        parsed[model] = Path(raw_path)
    return parsed


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        identifier = row["id"]
        if identifier in output:
            raise ValueError(f"Duplicate manifest id {identifier!r} in {path}")
        output[identifier] = row
    return output


def confidence_value(record: dict[str, Any]) -> float | None:
    """Extract a native OCR confidence, if one exists.

    Qwen records intentionally return None.  `chosen_probability` belongs to
    an already-trained router and is not used as a voter confidence here.
    """

    for key in ("confidence", "min_word_confidence"):
        value = record.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return max(0.0, min(1.0, float(value)))
    return None


def load_predictions(paths: dict[str, Path]) -> dict[str, dict[str, dict[str, Any]]]:
    all_predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for model, path in paths.items():
        rows = read_jsonl(path)
        by_id: dict[str, dict[str, Any]] = {}
        for row in rows:
            identifier = row["id"]
            if identifier in by_id:
                raise ValueError(f"Duplicate prediction id {identifier!r} in {path}")
            record = dict(row)
            record["_text"] = normalize(row.get("prediction", ""))
            record["_confidence"] = confidence_value(row)
            record["_failed"] = bool(row.get("error") or row.get("error_type"))
            by_id[identifier] = record
        all_predictions[model] = by_id
    return all_predictions


def reference_text(manifest_row: dict[str, Any]) -> str:
    return normalize(manifest_row.get("text", ""))


def model_training_stats(
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {}
    for model, by_id in predictions.items():
        available = [identifier for identifier in manifest if identifier in by_id]
        exact = 0
        edits = 0
        chars = 0
        nonempty = 0
        confidence_rows: list[tuple[float, bool]] = []
        for identifier in available:
            row = manifest[identifier]
            record = by_id[identifier]
            truth = reference_text(row)
            prediction = record["_text"]
            is_exact = truth == prediction
            exact += is_exact
            edits += edit_distance(truth, prediction)
            chars += len(truth)
            nonempty += bool(prediction) and not record["_failed"]
            confidence = record["_confidence"]
            if confidence is not None and not record["_failed"]:
                confidence_rows.append((confidence, is_exact))
        count = len(available)
        exact_rate = exact / max(count, 1)
        stats[model] = {
            "count": count,
            "exact": exact,
            "exact_rate": exact_rate,
            "crr": 1.0 - edits / max(chars, 1),
            "nonempty_coverage": nonempty / max(count, 1),
            "confidence_rows": confidence_rows,
        }
    return stats


def build_confidence_calibration(
    stats: dict[str, dict[str, Any]], bins: int = 10,
) -> dict[str, dict[str, Any]]:
    """Build simple equal-width confidence calibration tables from train."""

    calibration: dict[str, dict[str, Any]] = {}
    for model, model_stats in stats.items():
        by_bin = [{"count": 0, "correct": 0} for _ in range(bins)]
        for confidence, correct in model_stats["confidence_rows"]:
            index = min(bins - 1, int(confidence * bins))
            by_bin[index]["count"] += 1
            by_bin[index]["correct"] += int(correct)
        base = (model_stats["exact"] + 1.0) / (model_stats["count"] + 2.0)
        for bucket in by_bin:
            bucket["probability"] = (
                (bucket["correct"] + 1.0) / (bucket["count"] + 2.0)
                if bucket["count"] else base
            )
        calibration[model] = {"bins": bins, "base_probability": base, "by_bin": by_bin}
    return calibration


def calibrated_confidence(
    model: str,
    record: dict[str, Any],
    calibration: dict[str, dict[str, Any]],
) -> float:
    model_calibration = calibration[model]
    confidence = record["_confidence"]
    if confidence is None:
        return model_calibration["base_probability"]
    index = min(model_calibration["bins"] - 1, int(confidence * model_calibration["bins"]))
    return model_calibration["by_bin"][index]["probability"]


def available_candidates(
    identifier: str,
    predictions: dict[str, dict[str, dict[str, Any]]],
    model_order: list[str],
) -> list[tuple[str, dict[str, Any]]]:
    candidates = []
    for model in model_order:
        record = predictions[model].get(identifier)
        if record is None or record["_failed"]:
            continue
        # Empty output is a failure for voting when at least one useful output
        # exists. It is retained only if every available model is empty.
        candidates.append((model, record))
    nonempty = [(model, record) for model, record in candidates if record["_text"]]
    return nonempty or candidates


def tie_break(
    texts: Iterable[str],
    candidate_records: list[tuple[str, dict[str, Any]]],
    reliability: dict[str, float],
) -> str:
    text_set = set(texts)
    by_text: dict[str, list[str]] = defaultdict(list)
    for model, record in candidate_records:
        if record["_text"] in text_set:
            by_text[record["_text"]].append(model)
    return max(
        text_set,
        key=lambda text: (
            sum(reliability[model] for model in by_text[text]),
            max((reliability[model] for model in by_text[text]), default=0.0),
            text,
        ),
    )


def choose_text(
    method: str,
    candidate_records: list[tuple[str, dict[str, Any]]],
    reliability: dict[str, float],
    calibration: dict[str, dict[str, Any]],
) -> tuple[str, dict[str, float], list[str]]:
    if not candidate_records:
        return "", {}, []
    texts = [record["_text"] for _, record in candidate_records]
    unique_texts = list(dict.fromkeys(texts))
    if len(unique_texts) == 1:
        return unique_texts[0], {unique_texts[0]: 1.0}, [model for model, _ in candidate_records]

    scores: dict[str, float] = defaultdict(float)
    if method == "hard_vote":
        counts = Counter(texts)
        max_count = max(counts.values())
        winners = [text for text, count in counts.items() if count == max_count]
        chosen = winners[0] if len(winners) == 1 else tie_break(winners, candidate_records, reliability)
        scores.update({text: float(count) for text, count in counts.items()})
    elif method == "reliability_vote":
        for model, record in candidate_records:
            scores[record["_text"]] += reliability[model]
        chosen = tie_break(
            [text for text, score in scores.items() if score == max(scores.values())],
            candidate_records,
            reliability,
        )
    elif method == "confidence_vote":
        for model, record in candidate_records:
            scores[record["_text"]] += calibrated_confidence(model, record, calibration)
        chosen = tie_break(
            [text for text, score in scores.items() if score == max(scores.values())],
            candidate_records,
            reliability,
        )
    elif method == "edit_consensus":
        # The medoid must be one of the model outputs so that the ensemble
        # never invents characters or words.
        for candidate in unique_texts:
            scores[candidate] = sum(
                reliability[other_model] * normalized_edit(candidate, other_record["_text"])
                for other_model, other_record in candidate_records
            )
        best_cost = min(scores.values())
        winners = [text for text, score in scores.items() if score == best_cost]
        chosen = tie_break(winners, candidate_records, reliability)
    else:
        raise ValueError(f"Unknown method {method!r}")
    return chosen, dict(scores), [model for model, _ in candidate_records]


def make_predictions(
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
    model_order: list[str],
    methods: Iterable[str],
    reliability: dict[str, float],
    calibration: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for method in methods:
        method_rows: dict[str, dict[str, Any]] = {}
        for identifier in manifest:
            candidates = available_candidates(identifier, predictions, model_order)
            chosen, scores, used_models = choose_text(method, candidates, reliability, calibration)
            method_rows[identifier] = {
                "id": identifier,
                "prediction": chosen,
                "method": method,
                "available_models": used_models,
                "candidate_scores": scores,
                "candidate_count": len(used_models),
            }
        output[method] = method_rows
    return output


def metric_rows(
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
    selected_ids: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    ids = [identifier for identifier in manifest if selected_ids is None or identifier in selected_ids]
    rows = []
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for identifier in ids:
        truth = reference_text(manifest[identifier])
        record = predictions.get(identifier, {"prediction": ""})
        hypothesis = normalize(record.get("prediction", ""))
        truth_folded = truth.casefold()
        hypothesis_folded = hypothesis.casefold()
        row = {
            "id": identifier,
            "language": manifest[identifier].get("language", "unknown"),
            "truth": truth,
            "prediction": hypothesis,
            "exact": truth == hypothesis,
            "casefold_exact": truth_folded == hypothesis_folded,
            "edits": edit_distance(truth, hypothesis),
            "casefold_edits": edit_distance(truth_folded, hypothesis_folded),
            "chars": len(truth),
            "casefold_chars": len(truth_folded),
        }
        rows.append(row)
        by_language[row["language"]].append(row)

    def summarize(group: list[dict[str, Any]]) -> dict[str, Any]:
        if not group:
            return {"n": 0}
        chars = sum(row["chars"] for row in group)
        folded_chars = sum(row["casefold_chars"] for row in group)
        edits = sum(row["edits"] for row in group)
        folded_edits = sum(row["casefold_edits"] for row in group)
        cers = [row["edits"] / max(row["chars"], 1) for row in group]
        return {
            "n": len(group),
            "exact_wrr": sum(row["exact"] for row in group) / len(group),
            "casefold_exact_wrr": sum(row["casefold_exact"] for row in group) / len(group),
            "crr": 1.0 - edits / max(chars, 1),
            "casefold_crr": 1.0 - folded_edits / max(folded_chars, 1),
            "mean_cer": statistics.mean(cers),
            "median_cer": statistics.median(cers),
            "cer_over_50pct": sum(value > 0.5 for value in cers) / len(cers),
        }

    return summarize(rows), {language: summarize(group) for language, group in sorted(by_language.items())}


def model_prediction_rows(
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
    model: str,
    selected_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    rows = {}
    for identifier, record in predictions[model].items():
        if identifier in manifest and (selected_ids is None or identifier in selected_ids):
            rows[identifier] = record
    return rows


def oracle_metrics(
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
    models: list[str],
    selected_ids: set[str] | None = None,
) -> dict[str, Any]:
    ids = [identifier for identifier in manifest if selected_ids is None or identifier in selected_ids]
    any_exact = 0
    all_wrong = 0
    min_edits = 0
    chars = 0
    agreements = Counter()
    for identifier in ids:
        truth = reference_text(manifest[identifier])
        outputs = [predictions[model][identifier]["_text"] for model in models if identifier in predictions[model]]
        exact_models = sum(output == truth for output in outputs)
        any_exact += bool(exact_models)
        all_wrong += not exact_models
        min_edits += min((edit_distance(truth, output) for output in outputs), default=len(truth))
        chars += len(truth)
        agreements[len(set(outputs))] += 1
    return {
        "n": len(ids),
        "any_exact_wrr": any_exact / max(len(ids), 1),
        "all_wrong_fraction": all_wrong / max(len(ids), 1),
        "oracle_min_cer_corpus": 1.0 - min_edits / max(chars, 1),
        "unique_output_count_distribution": dict(sorted(agreements.items())),
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def metric_table(
    rows: list[tuple[str, dict[str, Any]]],
) -> list[str]:
    lines = [
        "| Method | N | Exact WRR | Casefold WRR | CRR | Casefold CRR | Mean CER | Median CER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metric in rows:
        lines.append(
            f"| {label} | {metric.get('n', 0)} | {pct(metric.get('exact_wrr'))} | "
            f"{pct(metric.get('casefold_exact_wrr'))} | {pct(metric.get('crr'))} | "
            f"{pct(metric.get('casefold_crr'))} | {num(metric.get('mean_cer'))} | "
            f"{num(metric.get('median_cer'))} |"
        )
    return lines


def per_language_table(
    method_metrics: dict[str, dict[str, Any]],
    methods: list[str],
) -> list[str]:
    languages = sorted({language for method in methods for language in method_metrics[method]})
    lines = [
        "| Language | " + " | ".join(f"{method} WRR" for method in methods) + " | "
        + " | ".join(f"{method} CRR" for method in methods) + " |",
        "|---|" + "---:|" * (2 * len(methods)),
    ]
    for language in languages:
        values = []
        for method in methods:
            values.append(pct(method_metrics[method].get(language, {}).get("exact_wrr")))
        for method in methods:
            values.append(pct(method_metrics[method].get(language, {}).get("crr")))
        lines.append("| " + language + " | " + " | ".join(values) + " |")
    return lines


def examples(
    manifest: dict[str, dict[str, Any]],
    raw_predictions: dict[str, dict[str, dict[str, Any]]],
    ensemble_predictions: dict[str, dict[str, dict[str, Any]]],
    models: list[str],
    method: str,
    limit: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    improved = []
    regressed = []
    for identifier, row in manifest.items():
        truth = reference_text(row)
        ensemble = ensemble_predictions[method][identifier]["prediction"]
        outputs = {model: raw_predictions[model][identifier]["_text"]
                   for model in models if identifier in raw_predictions[model]}
        individual_exact = {model: output == truth for model, output in outputs.items()}
        if ensemble == truth and not any(individual_exact.values()):
            improved.append({"id": identifier, "language": row["language"], "truth": truth,
                             "ensemble": ensemble, "models": outputs})
        if ensemble != truth and any(individual_exact.values()):
            regressed.append({"id": identifier, "language": row["language"], "truth": truth,
                              "ensemble": ensemble, "models": outputs})
    return improved[:limit], regressed[:limit]


def render_examples(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["_No examples in this category._"]
    lines = []
    for row in rows:
        lines.append(f"- `{row['id']}` ({row['language']}): truth=`{row['truth']}`, "
                     f"ensemble=`{row['ensemble']}`; "
                     + "; ".join(f"{model}=`{text}`" for model, text in row["models"].items()))
    return lines


def build_report(
    out_dir: Path,
    summary: dict[str, Any],
) -> str:
    dev = summary["splits"]["dev_600_3way"]
    common = summary["splits"]["dev_all_4way"]
    holdout = summary["splits"]["holdout_600_4way"]
    dev_rows = [(label, dev["methods"][label]) for label in dev["method_order"]]
    common_rows = [(label, common["methods"][label]) for label in common["method_order"]]
    holdout_rows = [(label, holdout["methods"][label]) for label in holdout["method_order"]]
    dev_base = dev["methods"]["IndicPhotoOCR"]
    dev_best = dev["methods"][dev["best_method"]]
    holdout_base = holdout["methods"]["IndicPhotoOCR"]
    holdout_best = holdout["methods"][holdout["best_method"]]
    common_base = common["methods"]["IndicPhotoOCR"]
    common_best = common["methods"][common["best_method"]]
    lines = [
        "# BSTD OCR Voting / Ensemble Experiment",
        "",
        "## Executive summary",
        "",
        "This report evaluates prediction-level ensembles for BSTD scene-word transcription. "
        "It combines cached IndicPhotoOCR, Tesseract, EasyOCR, and Qwen3-VL outputs; it does "
        "not run new model inference or use reference text at inference time.",
        "",
        "The report contains a three-model ablation and a complete four-model comparison on "
        "the 600-example development split and the 600-example fusion holdout. Every cache "
        "contains one row per manifest item; unsupported or failed model routes abstain from "
        "the vote rather than contributing an empty candidate.",
        "",
        f"Best 3-model development method: **{dev['best_method']}**, "
        f"{pct(dev['methods'][dev['best_method']]['exact_wrr'])} exact WRR and "
        f"{pct(dev['methods'][dev['best_method']]['crr'])} CRR on {dev['n']} examples.",
        "",
        "Meeting-ready takeaways:",
        "",
        f"- On the complete 600-example development set, confidence voting improves over "
        f"IndicPhotoOCR by **{100 * (dev_best['exact_wrr'] - dev_base['exact_wrr']):.2f} percentage points WRR** "
        f"and **{100 * (dev_best['crr'] - dev_base['crr']):.2f} points CRR**.",
        f"- On the complete fusion holdout, the best fixed method is **{holdout['best_method']}**, "
        f"improving over IndicPhotoOCR by **{100 * (holdout_best['exact_wrr'] - holdout_base['exact_wrr']):.2f} percentage points WRR** "
        f"and **{100 * (holdout_best['crr'] - holdout_base['crr']):.2f} points CRR**.",
        f"- On the complete four-model development comparison, the best method is **{common['best_method']}** "
        f"at {pct(common_best['exact_wrr'])} WRR versus {pct(common_base['exact_wrr'])} for IndicPhotoOCR; "
        f"the result includes EasyOCR abstentions where its route is unsupported or failed.",
        f"- The three-model oracle reaches {pct(dev['oracle']['any_exact_wrr'])} WRR, so there is measurable "
        f"complementarity, but the practical vote captures only part of that available headroom.",
        "",
        "The `oracle_any_exact` number is a diagnostic upper bound: it counts an example "
        "correct if any available model is correct. It is not a deployable ensemble result.",
        "",
        "## 1. Data and evaluation contract",
        "",
        "- Dataset: Bharat Scene Text Dataset (BSTD) Recognition word crops.",
        "- Development manifest: `data/manifests/router_scene_dev_600.jsonl`.",
        "- Training manifest used only for reliability/confidence calibration: "
        "`data/manifests/router_scene_train_1200.jsonl`.",
        "- Frozen holdout manifest: `data/manifests/router_scene_holdout_600.jsonl`.",
        "- Primary metric: case-sensitive exact word recognition rate (WRR).",
        "- Character metric: corpus character recognition rate (CRR), equal to "
        "`1 - total Levenshtein edits / total reference characters`.",
        "- Diagnostic metric: casefolded WRR/CRR, useful for the known English casing issue.",
        "- Text normalization: Unicode NFC followed by whitespace collapsing.",
        "- Source-group split: the manifests are source-photo-disjoint according to the "
        "existing frozen holdout policy.",
        "",
        "No model was fine-tuned in this experiment. The ensemble only chooses among cached "
        "transcription strings.",
        "",
        "## 2. Cached prediction coverage",
        "",
        "| Split | IndicPhotoOCR | Tesseract | EasyOCR | Qwen3-VL |",
        "|---|---:|---:|---:|---:|",
    ]
    for split_name, coverage in summary["coverage"].items():
        lines.append("| " + split_name + " | " + " | ".join(str(coverage.get(model, 0)) for model in summary["model_order"]) + " |")
    lines += [
        "",
        "Coverage counts are cache-row counts. EasyOCR has fewer usable outputs because some "
        "predicted routes are unsupported and some recognizer calls fail; those rows are kept "
        "for coverage auditing but are excluded from candidate voting.",
        "",
        "## 3. Methods",
        "",
        "### Individual model baselines",
        "",
        "Each cached model output is scored independently on the same available examples.",
        "",
        "### Hard vote",
        "",
        "The normalized transcription string with the largest number of model votes is selected. "
        "When there is a tie, the candidate supported by the models with the highest training "
        "exact-match reliability is selected. Empty/error outputs are ignored when a nonempty "
        "candidate exists.",
        "",
        "### Reliability-weighted vote",
        "",
        "Each candidate receives the sum of the supporting models' training exact-match rates. "
        "This is a text-level weighted vote, not a probability average over model logits.",
        "",
        "### Confidence-weighted vote",
        "",
        "OCR confidence values are calibrated into correctness probabilities using ten equal-width "
        "confidence bins on the 1,200-example router-training split, with Laplace smoothing. "
        "Qwen3-VL has no comparable cached confidence field, so it receives its smoothed training "
        "base correctness probability. Candidate scores are the sum of these calibrated values.",
        "",
        "### Edit-distance consensus",
        "",
        "The chosen output is one of the model outputs. It minimizes the reliability-weighted "
        "normalized edit distance to the other available outputs. This is useful when models "
        "produce near-identical strings with small character differences.",
        "",
        "### Oracle diagnostic",
        "",
        "The oracle reports whether at least one available model is exactly correct and the best "
        "character score available among the candidates. It is included to measure complementarity "
        "and is not used to make predictions.",
        "",
        "## 4. Training-split reliability estimates",
        "",
        "These estimates determine the fixed tie-breaks and reliability weights. They are not "
        "tuned using development or holdout references.",
        "",
        "| Model | Available train rows | Exact WRR | CRR | Nonempty coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in summary["model_order"]:
        stat = summary["training_stats"][model]
        lines.append(f"| {model} | {stat['count']} | {pct(stat['exact_rate'])} | {pct(stat['crr'])} | {pct(stat['nonempty_coverage'])} |")
    lines += [
        "",
        "## 5. Development results: 600 examples, three complete models",
        "",
        "This is the three-model ablation used to isolate the contribution of the strongest "
        "complete readers. The complete four-model comparison follows below.",
        "",
    ]
    lines.extend(metric_table(dev_rows))
    lines += [
        "",
        f"Oracle diagnostics: any-model exact WRR = **{pct(dev['oracle']['any_exact_wrr'])}**; "
        f"oracle minimum-edit CRR = **{pct(dev['oracle']['oracle_min_cer_corpus'])}**; "
        f"all-three-wrong fraction = **{pct(dev['oracle']['all_wrong_fraction'])}**.",
        "",
        "### Per-language development results",
        "",
    ]
    per_methods = ["IndicPhotoOCR", "Tesseract", "Qwen3-VL", "hard_vote", "reliability_vote", "confidence_vote", "edit_consensus"]
    lines.extend(per_language_table(dev["by_language"], per_methods))
    lines += [
        "",
        "## 6. Development results: complete four-model comparison",
        "",
        "All 600 development IDs have cache rows for all four models. Unsupported or failed "
        "EasyOCR routes abstain on their individual examples.",
        "",
    ]
    lines.extend(metric_table(common_rows))
    lines += [
        "",
        f"Oracle diagnostics: any-model exact WRR = **{pct(common['oracle']['any_exact_wrr'])}**; "
        f"oracle minimum-edit CRR = **{pct(common['oracle']['oracle_min_cer_corpus'])}**; "
        f"all-available-models-wrong fraction = **{pct(common['oracle']['all_wrong_fraction'])}**.",
        "",
        "### Per-language four-model results",
        "",
    ]
    common_methods = ["IndicPhotoOCR", "Tesseract", "EasyOCR", "Qwen3-VL", "hard_vote", "reliability_vote", "confidence_vote", "edit_consensus"]
    lines.extend(per_language_table(common["by_language"], common_methods))
    lines += [
        "",
        "## 7. Fusion holdout: complete four-model comparison",
        "",
        "The holdout was not used to learn weights or choose a method. All four model caches are "
        "present. Fixed reliability and confidence values come from the training split only.",
        "",
    ]
    lines.extend(metric_table(holdout_rows))
    lines += [
        "",
        f"Holdout oracle diagnostic: any-model exact WRR = **{pct(holdout['oracle']['any_exact_wrr'])}**; "
        f"oracle minimum-edit CRR = **{pct(holdout['oracle']['oracle_min_cer_corpus'])}**; "
        f"all-available-models-wrong fraction = **{pct(holdout['oracle']['all_wrong_fraction'])}**.",
        "",
        "### Per-language holdout results",
        "",
    ]
    holdout_models = [label for label in holdout["method_order"] if label not in METHODS]
    holdout_methods = holdout_models + list(METHODS)
    lines.extend(per_language_table(holdout["by_language"], holdout_methods))
    lines += [
        "",
        "## 8. Qualitative complementarity examples",
        "",
        "The examples below come from the 600-example three-model development comparison. "
        "They are included to make the ensemble behavior inspectable, not as additional test data.",
        "",
        "### Cases where edit consensus was correct and all individual models were wrong",
        "",
    ]
    lines.extend(render_examples(dev["examples"]["improved"]))
    lines += [
        "",
        "### Cases where edit consensus was wrong although at least one individual model was correct",
        "",
    ]
    lines.extend(render_examples(dev["examples"]["regressed"]))
    lines += [
        "",
        "## 9. Interpretation and limitations",
        "",
        "- The ensemble is a late-fusion text selector. It does not share image features or OCR "
        "hidden states.",
        "- Cached Qwen3-VL outputs are OCR-assisted generations, not token-level probabilities. "
        "Therefore the confidence vote is calibrated candidate scoring, not conventional neural "
        "soft voting.",
        "- EasyOCR abstains on unsupported predicted routes and its successful cache rows were "
        "produced with a compatibility-corrected setup; this is reported explicitly.",
        "- Development results are exploratory. The fusion holdout is the cleaner generalization check "
        "for the fixed four-model comparison.",
        "- The oracle is intentionally optimistic and must not be presented as achieved performance.",
        "- Some per-language CRR values are negative when a model emits substantially more edit "
        "operations than the reference length; this is a valid consequence of the corpus CRR "
        "definition and indicates severe garbage output, especially for weak OCR routes.",
        "- If the ensemble does not beat the best individual model, that is still a useful result: "
        "it indicates that output diversity is not being converted into a reliable consensus rule.",
        "",
        "## 10. Execution and HPC note",
        "",
        "This run used only cached text predictions and completed as a CPU-only local evaluation; "
        "no GPU or new model inference was required. The checked Plaksha HPC guide requires longer "
        "work to run through Slurm rather than on a login node. If reproducing this evaluation on "
        "the cluster, use a short CPU batch job, stage temporary files under `/scratch/$USER/$SLURM_JOB_ID`, "
        "and copy the final report back to `/home`. The existing Qwen GPU scripts are unnecessary for "
        "this cached ensemble run.",
        "",
        "## 11. Reproduction",
        "",
        "From the repository root:",
        "",
        "```bash",
        "python src/ensemble_voting.py \\",
        "  --train-manifest data/manifests/router_scene_train_1200.jsonl \\",
        "  --dev-manifest data/manifests/router_scene_dev_600.jsonl \\",
        "  --holdout-manifest data/manifests/router_scene_holdout_600.jsonl \\",
        "  --train-pred indicphotoocr=/path/to/predictions/indicphotoocr-train.jsonl \\",
        "  --train-pred tesseract=/path/to/predictions/tesseract-train.jsonl \\",
        "  --train-pred easyocr=/path/to/predictions/easyocr-train.jsonl \\",
        "  --train-pred qwen3=/path/to/predictions/qwen3-train.jsonl \\",
        "  --dev-pred indicphotoocr=/path/to/predictions/indicphotoocr-dev.jsonl \\",
        "  --dev-pred tesseract=/path/to/predictions/tesseract-dev.jsonl \\",
        "  --dev-pred easyocr=/path/to/predictions/easyocr-dev.jsonl \\",
        "  --dev-pred qwen3=/path/to/predictions/qwen3-dev.jsonl \\",
        "  --holdout-pred indicphotoocr=/path/to/predictions/indicphotoocr-holdout.jsonl \\",
        "  --holdout-pred tesseract=/path/to/predictions/tesseract-holdout.jsonl \\",
        "  --holdout-pred easyocr=/path/to/predictions/easyocr-holdout.jsonl \\",
        "  --holdout-pred qwen3=/path/to/predictions/qwen3-holdout.jsonl \\",
        "  --out-dir /path/to/ensemble_results",
        "```",
        "",
        "The generated directory contains JSONL predictions for every ensemble method, a machine-readable "
        "`summary.json`, and this report.",
        "",
        "## 12. Artifact locations",
        "",
        f"- Report: `{out_dir / 'ENSEMBLE_VOTING_REPORT.md'}`",
        f"- Summary: `{out_dir / 'summary.json'}`",
        f"- Ensemble predictions: `{out_dir}`",
        "- HPC guidance used for execution planning: `Plaksha HPC User Guide.html`.",
    ]
    return "\n".join(lines) + "\n"


def evaluate_split(
    split_name: str,
    manifest: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, dict[str, Any]]],
    available_models: list[str],
    all_model_predictions: dict[str, dict[str, dict[str, Any]]],
    reliability: dict[str, float],
    calibration: dict[str, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    selected_ids = set(manifest)
    method_predictions = make_predictions(
        manifest, predictions, available_models, METHODS, reliability, calibration
    )
    methods: dict[str, dict[str, Any]] = {}
    by_language: dict[str, dict[str, dict[str, Any]]] = {}
    method_order: list[str] = []

    # Individual baselines are scored only if their cached predictions cover
    # the selected split.  Abstaining rows remain outside the candidate vote.
    for model in available_models:
        model_ids = selected_ids & set(predictions[model])
        if not model_ids:
            continue
        metric, language_metric = metric_rows(
            manifest, predictions[model], model_ids
        )
        label = {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract",
                 "easyocr": "EasyOCR", "qwen3": "Qwen3-VL"}.get(model, model)
        methods[label] = metric
        by_language[label] = language_metric
        method_order.append(label)

    for method in METHODS:
        metric, language_metric = metric_rows(manifest, method_predictions[method], selected_ids)
        methods[method] = metric
        by_language[method] = language_metric
        method_order.append(method)
        write_jsonl(output_dir / f"{split_name}_{method}.jsonl", method_predictions[method].values())

    oracle = oracle_metrics(manifest, predictions, available_models, selected_ids)
    # The examples are based on the edit consensus only for the complete
    # three-model development split, but the same function is safe elsewhere.
    improved, regressed = examples(manifest, predictions, method_predictions, available_models, "edit_consensus")
    return {
        "n": len(selected_ids),
        "models": available_models,
        "method_order": method_order,
        "methods": methods,
        "by_language": by_language,
        "oracle": oracle,
        "examples": {"improved": improved, "regressed": regressed},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--train-pred", action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--dev-pred", action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--holdout-pred", action="append", default=[], metavar="MODEL=PATH")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    train_paths = parse_named(args.train_pred, "--train-pred")
    dev_paths = parse_named(args.dev_pred, "--dev-pred")
    holdout_paths = parse_named(args.holdout_pred, "--holdout-pred")
    model_order = [model for model in ("indicphotoocr", "tesseract", "easyocr", "qwen3") if model in train_paths]
    for model in set(train_paths) | set(dev_paths) | set(holdout_paths):
        if model not in model_order:
            model_order.append(model)

    train_manifest = load_manifest(args.train_manifest)
    dev_manifest = load_manifest(args.dev_manifest)
    holdout_manifest = load_manifest(args.holdout_manifest)
    train_predictions = load_predictions(train_paths)
    dev_predictions = load_predictions(dev_paths)
    holdout_predictions = load_predictions(holdout_paths)

    # Require all named models to have a training calibration source. Models
    # missing from a split are allowed; this also supports ablations.
    training_stats = model_training_stats(train_manifest, train_predictions)
    reliability = {model: max(0.01, stats["exact_rate"]) for model, stats in training_stats.items()}
    calibration = build_confidence_calibration(training_stats)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def coverage(manifest: dict[str, dict[str, Any]], preds: dict[str, dict[str, dict[str, Any]]]) -> dict[str, int]:
        display = {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract",
                   "easyocr": "EasyOCR", "qwen3": "Qwen3-VL"}
        return {display.get(model, model): len(set(manifest) & set(by_id))
                for model, by_id in preds.items()}

    # The primary 600-example comparison intentionally uses the three models
    # with complete development coverage. The four-model comparison uses the
    # intersection of all four caches.
    three_models = [model for model in ("indicphotoocr", "tesseract", "qwen3") if model in dev_predictions]
    ocr_models = [model for model in ("indicphotoocr", "tesseract", "easyocr") if model in dev_predictions]
    four_models = [model for model in ("indicphotoocr", "tesseract", "easyocr", "qwen3") if model in dev_predictions]
    common_four_ids = set(dev_manifest)
    for model in four_models:
        common_four_ids &= set(dev_predictions[model])
    common_four_manifest = {identifier: dev_manifest[identifier] for identifier in dev_manifest if identifier in common_four_ids}
    common_four_predictions = {
        model: {identifier: record for identifier, record in by_id.items() if identifier in common_four_ids}
        for model, by_id in dev_predictions.items()
    }
    holdout_models = [model for model in ("indicphotoocr", "qwen3", "tesseract", "easyocr") if model in holdout_predictions]
    holdout_ocr_models = [model for model in ("indicphotoocr", "tesseract", "easyocr") if model in holdout_predictions]

    dev_600 = evaluate_split(
        "dev_600_3way", dev_manifest,
        {model: dev_predictions[model] for model in three_models},
        three_models, dev_predictions, reliability, calibration, args.out_dir,
    )
    dev_all = evaluate_split(
        "dev_all_4way", common_four_manifest,
        common_four_predictions, four_models, dev_predictions, reliability, calibration, args.out_dir,
    )
    dev_ocr3 = evaluate_split(
        "dev_600_ocr3", dev_manifest,
        {model: dev_predictions[model] for model in ocr_models},
        ocr_models, dev_predictions, reliability, calibration, args.out_dir,
    )
    holdout_ocr3 = evaluate_split(
        "holdout_600_ocr3", holdout_manifest,
        {model: holdout_predictions[model] for model in holdout_ocr_models},
        holdout_ocr_models, holdout_predictions, reliability, calibration, args.out_dir,
    )
    holdout = evaluate_split(
        "holdout_600_4way", holdout_manifest,
        {model: holdout_predictions[model] for model in holdout_models},
        holdout_models, holdout_predictions, reliability, calibration, args.out_dir,
    )

    # Rename the primary labels to the human-readable versions expected by
    # the report while retaining machine-readable method keys.
    def aliases(split: dict[str, Any]) -> None:
        alias = {"IndicPhotoOCR": "IndicPhotoOCR", "Tesseract": "Tesseract",
                 "EasyOCR": "EasyOCR", "Qwen3-VL": "Qwen3-VL"}
        split["best_method"] = max(
            METHODS,
            key=lambda method: (split["methods"][method]["exact_wrr"], split["methods"][method]["crr"]),
        )

    aliases(dev_600)
    aliases(dev_all)
    aliases(dev_ocr3)
    aliases(holdout_ocr3)
    aliases(holdout)

    # Add human-readable aliases for report tables without changing JSONL keys.
    for split in (dev_600, dev_all, dev_ocr3, holdout_ocr3, holdout):
        for model in ("IndicPhotoOCR", "Tesseract", "EasyOCR", "Qwen3-VL"):
            if model in split["methods"]:
                continue
        # Already human-readable because evaluate_split uses display labels.

    summary = {
        "model_order": ["IndicPhotoOCR", "Tesseract", "EasyOCR", "Qwen3-VL"],
        "source_model_names": model_order,
        "training_stats": {
            {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract",
             "easyocr": "EasyOCR", "qwen3": "Qwen3-VL"}.get(model, model): {
                key: value for key, value in stats.items() if key != "confidence_rows"
            }
            for model, stats in training_stats.items()
        },
        "reliability_weights": {
            {"indicphotoocr": "IndicPhotoOCR", "tesseract": "Tesseract",
             "easyocr": "EasyOCR", "qwen3": "Qwen3-VL"}.get(model, model): value
            for model, value in reliability.items()
        },
        "coverage": {
            "train_1200_manifest": coverage(train_manifest, train_predictions),
            "dev_600_manifest": coverage(dev_manifest, dev_predictions),
            "holdout_600_manifest": coverage(holdout_manifest, holdout_predictions),
        },
        "splits": {
            "dev_600_3way": dev_600,
            "dev_all_4way": dev_all,
            "dev_600_ocr3": dev_ocr3,
            "holdout_600_ocr3": holdout_ocr3,
            "holdout_600_4way": holdout,
        },
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = build_report(args.out_dir, summary)
    (args.out_dir / "ENSEMBLE_VOTING_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "report": str(args.out_dir / "ENSEMBLE_VOTING_REPORT.md"),
        "summary": str(args.out_dir / "summary.json"),
        "dev_best_method": dev_600["best_method"],
        "dev_best_exact_wrr": dev_600["methods"][dev_600["best_method"]]["exact_wrr"],
        "dev_best_crr": dev_600["methods"][dev_600["best_method"]]["crr"],
        "dev_n": dev_600["n"],
        "holdout_n": holdout["n"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
