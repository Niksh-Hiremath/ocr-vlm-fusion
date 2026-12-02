"""Score cached word-recognition predictions with explicit failure coverage."""

import argparse
import json
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def summarize(rows):
    if not rows:
        return {"count": 0}
    cers = [r["cer"] for r in rows]
    casefold_cers = [r["casefold_cer"] for r in rows]
    seconds = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    out = {
        "count": len(rows),
        "error_count": sum(r["error"] for r in rows),
        "exact_match": round(sum(r["exact"] for r in rows) / len(rows), 4),
        "casefold_exact_match": round(sum(r["casefold_exact"] for r in rows) / len(rows), 4),
        "mean_cer": round(statistics.mean(cers), 4),
        "casefold_mean_cer": round(statistics.mean(casefold_cers), 4),
        "median_cer": round(statistics.median(cers), 4),
        "cer_over_50pct": round(sum(x > 0.5 for x in cers) / len(rows), 4),
    }
    if seconds:
        out["latency_p50_s"] = round(statistics.median(seconds), 4)
        out["latency_p95_s"] = round(seconds[int(0.95 * (len(seconds) - 1))], 4)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    manifest = list(read_jsonl(args.manifest))
    predictions = {}
    for record in read_jsonl(args.predictions):
        if record["id"] in predictions:
            raise SystemExit(f"duplicate prediction: {record['id']}")
        predictions[record["id"]] = record
    expected = {r["id"] for r in manifest}
    extra = set(predictions) - expected
    if extra:
        raise SystemExit(f"{len(extra)} predictions outside manifest")
    rows = []
    by_language = defaultdict(list)
    for record in manifest:
        prediction = predictions.get(record["id"], {"prediction": ""})
        reference = normalize(record["text"])
        hypothesis = normalize(prediction.get("prediction", ""))
        row = {
            "cer": edit_distance(reference, hypothesis) / max(len(reference), 1),
            "exact": reference == hypothesis,
            "casefold_cer": edit_distance(reference.casefold(), hypothesis.casefold())
            / max(len(reference.casefold()), 1),
            "casefold_exact": reference.casefold() == hypothesis.casefold(),
            "seconds": prediction.get("seconds"),
            "error": bool(prediction.get("error") or prediction.get("error_type")),
        }
        rows.append(row)
        by_language[record["language"]].append(row)
    print(json.dumps({
        "prediction_coverage": round(len(predictions) / max(len(expected), 1), 4),
        "successful_coverage": round(sum(
            bool(r.get("prediction")) and not (r.get("error") or r.get("error_type"))
            for r in predictions.values()) / max(len(expected), 1), 4),
        "overall": summarize(rows),
        "by_language": {k: summarize(v) for k, v in sorted(by_language.items())},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
