"""Freeze a balanced scene-word holdout before viewing any fusion scores."""

import argparse
import json
from pathlib import Path

from select_router_scene import read_jsonl, select, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-language", type=int, default=50)
    args = parser.parse_args()
    train = list(read_jsonl(args.train))
    dev = list(read_jsonl(args.dev))
    holdout = select(read_jsonl(args.test), args.per_language, set())
    previous_ids = {row["id"] for row in train + dev}
    previous_groups = {row["source_group"] for row in train + dev}
    assert not previous_ids.intersection(row["id"] for row in holdout)
    assert not previous_groups.intersection(row["source_group"] for row in holdout)
    write(args.out, holdout)
    print(json.dumps({"holdout_crops": len(holdout),
                      "source_groups": len({row["source_group"] for row in holdout}),
                      "per_language": args.per_language}))


if __name__ == "__main__":
    main()
