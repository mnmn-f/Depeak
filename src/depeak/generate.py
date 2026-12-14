"""Generate task or safety benchmark responses from a Depeak checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from .checkpoints import DTYPES, load_checkpoint
from .data import prompt, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--data-key", default="utility_eval", help="JSON object key, if applicable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_checkpoint(args.checkpoint, device, args.dtype)
    rows = read_rows(args.data, args.data_key)
    eos_id = tokenizer.eos_token_id
    with args.output.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for index, row in enumerate(rows):
            ids = tokenizer(prompt(row), return_tensors="pt").input_ids.to(device)
            output = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                max_new_tokens=args.max_new_tokens, eos_token_id=eos_id, pad_token_id=eos_id,
            )
            added = output[0, ids.shape[-1]:].tolist()
            answer = tokenizer.decode(added, skip_special_tokens=True).strip()
            record = {"id": row.get("id", row.get("question_id", index)),
                      "output": answer, "generated_token_ids": added}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
