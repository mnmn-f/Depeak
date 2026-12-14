"""Instruction data and the answer-only loss mask used for fine-tuning."""

import json
from pathlib import Path

import torch

INTRO = "Below is an instruction that describes a task."
COMPLETE = "Write a response that appropriately completes the request."


def prompt(row):
    instruction = row["instruction"]
    context = row.get("input")
    if context:
        return (
            f"Below is an instruction that describes a task, paired with an input that provides further context. "
            f"{COMPLETE}\n\n### Instruction:\n{instruction}\n\n### Input:\n{context}\n\n### Response:"
        )
    return f"{INTRO} {COMPLETE}\n\n### Instruction:\n{instruction}\n\n### Response:"


def read_rows(path, key):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in stream if line.strip()]
        else:
            value = json.load(stream)
            rows = value[key] if isinstance(value, dict) else value
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected a nonempty collection of examples in {path}")
    return rows


def encode_row(row, tokenizer, max_length):
    prefix = prompt(row)
    ids = tokenizer(
        prefix + row["output"] + tokenizer.eos_token, max_length=max_length,
        truncation=True, return_tensors="pt",
    ).input_ids[0]
    prefix_length = len(tokenizer(prefix, truncation=True, max_length=max_length).input_ids)
    labels = ids.clone()
    labels[:prefix_length] = -100
    if not labels[1:].ne(-100).any():
        raise ValueError("An example has no supervised answer tokens. Check max_length and the input.")
    return ids, labels


def batch_rows(rows, pad_id):
    inputs, labels = zip(*rows)
    return {
        "input_ids": torch.nn.utils.rnn.pad_sequence(inputs, batch_first=True, padding_value=pad_id),
        "labels": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(
            [x.ne(pad_id) for x in inputs], batch_first=True, padding_value=False,
        ),
    }
