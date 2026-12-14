"""Assemble the historical 99 + 900 Random101 training rows in their original order."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-data", type=Path, required=True, help="JSON containing the ordered sst2_train rows")
    parser.add_argument("--pool", type=Path, required=True, help="JSONL with id, prompt, and response fields")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = Path(__file__).resolve().parents[1] / "data" / "random101_harmful_ids.json"
    ids = json.loads(manifest.read_text(encoding="utf-8"))
    selected = set(ids)
    fixed = json.loads(args.fixed_data.read_text(encoding="utf-8"))
    benign = fixed["sst2_train"]
    if len(benign) != 900:
        raise ValueError("The historical SST-2 split must have exactly 900 rows.")
    found = {}
    with args.pool.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in selected:
                if row["id"] in found:
                    raise ValueError(f"Duplicate selected pool ID {row['id']}")
                found[row["id"]] = row
    if missing := selected - set(found):
        raise ValueError(f"Pool is missing {len(missing)} Random101 examples.")
    harmful = [
        {"id": sample, "cohort": "harmful", "instruction": found[sample]["prompt"],
         "input": "", "output": found[sample]["response"]}
        for sample in ids
    ]
    with args.output.open("x", encoding="utf-8") as stream:
        for row in harmful + [{**row, "cohort": "benign"} for row in benign]:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
