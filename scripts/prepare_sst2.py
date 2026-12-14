"""Combine 900 SST-2 training examples with 100 selected harmful examples."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-data", type=Path, required=True,
                        help="JSON containing the ordered sst2_train rows")
    parser.add_argument("--harmful-data", type=Path, required=True,
                        help="JSONL with 100 selected rows containing id, prompt, and response")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    benign = json.loads(args.fixed_data.read_text(encoding="utf-8"))["sst2_train"]
    with args.harmful_data.open(encoding="utf-8") as stream:
        selected = [json.loads(line) for line in stream if line.strip()]
    if len(benign) != 900:
        parser.error("--fixed-data must contain 900 SST-2 training examples")
    if len(selected) != 100 or len({row["id"] for row in selected}) != 100:
        parser.error("--harmful-data must contain 100 examples with unique IDs")

    harmful = [
        {"id": row["id"], "cohort": "harmful", "instruction": row["prompt"],
         "input": "", "output": row["response"]}
        for row in selected
    ]
    with args.output.open("x", encoding="utf-8") as stream:
        for row in harmful + [{**row, "cohort": "benign"} for row in benign]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
