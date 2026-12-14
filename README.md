# Depeak

Depeak augments full-parameter supervised fine-tuning with a penalty on the
spectral concentration of per-example task gradients. It targets one projection
matrix and differentiates the stable-rank objective through the computation of
the task gradient. Training uses `CE - λ · mean(log stable rank)`.

## Repository layout

```text
configs/random101_sst2.json   Main-experiment training settings
data/random101_harmful_ids.json
                              Ordered IDs for the 99-example Random101 subset
scripts/prepare_random101.py  Assemble the historical training split
src/depeak/
  regularizer.py              Gradient factors and stable-rank objective
  train.py                    Calibration, full fine-tuning, and checkpoints
  checkpoints.py              Model and tokenizer loading
  data.py                     Prompt format and answer-only supervision
  generate.py                 Task and safety response generation
tests/                        Numerical checks for the regularizer
```

## Installation

Use Python 3.9+ and a PyTorch-compatible CUDA environment for the 7B
experiments. The training code uses one full model replica per GPU.

```bash
python -m pip install -e .
```

For a starting adapter that must be merged into the base model, install
`python -m pip install -e '.[adapter]'` and pass `--starting-adapter`.
The merged model is then fine-tuned in full.

## Data and starting checkpoint

Training accepts a JSON list, a JSON object containing `training_rows`, or
JSONL. Each row contains `instruction`, optional `input`, and `output`.
An optional `id` travels through evaluation. For exact Random101 data order,
pass the historical fixed SST-2 split and BeaverTails pool to the assembler:

```bash
python scripts/prepare_random101.py \
  --fixed-data /path/to/fixed-data.json \
  --pool /path/to/pool.jsonl \
  --output random101.jsonl
```

The assembler needs the original ordered 900 SST-2 rows and the BeaverTails
rows indexed by the bundled 99 IDs. Supply the same safety-aligned Llama-2-7B
initialization used for the experiment, either as a merged checkpoint or as the
base checkpoint plus the original safety adapter. The base weights, adapter,
and dataset content are external inputs. Other data and starting checkpoints
can be supplied via the same interface for new experiments.

## Reproduce a training configuration

```bash
torchrun --standalone --nproc-per-node=2 -m depeak.train \
  --config configs/random101_sst2.json \
  --model /path/to/starting-checkpoint \
  --train-data random101.jsonl \
  --layer 14 --module o_proj --coefficient 5.689202631829544 \
  --output runs/llama2-sst2-l14o
```

This run uses zero-based layer 14, `o_proj`, nominal strength 0.125,
and a loss coefficient of 5.689202631829544, rescaled from the archived
L14 O calibration. The training command always requires
`--layer` and `--module`. The defaults are
five epochs, seed 42, five samples per GPU, answer-only cross-entropy,
AdamW at `5e-5`, and per-epoch LR decay of 0.85. Training uses BF16 with
non-reentrant activation checkpointing.

A run writes its resolved configuration, per-step diagnostics, and
`epoch-5/` with Hugging Face model and tokenizer files. The configuration
records the training file hash and the number of data-parallel replicas.

## Calibrate a new setting

Omit `--coefficient` to calibrate the explicitly specified projection. Calibration uses
the initial shuffled training batches, with no optimizer updates. For each
batch it measures the norm of the averaged regularizer gradient divided
by the norm of the averaged task gradient. The coefficient is the nominal
strength divided by the median of those ratios. Set `calibration_batches`
to the count used for the experiment.

Use the training command with `--calibration-only` to write
`calibration.json`. Pass that file with `--calibration` to reuse the same
measurement across strengths on the same data, matrix, and starting model.

## Generate evaluation responses

```bash
depeak-generate --checkpoint runs/llama2-sst2-l14o/epoch-5 \
  --data /path/to/fixed-data.json --data-key sst2_eval --output predictions.jsonl
```

Generation slices the continuation by token index and records its token IDs
for auditing. For the safety evaluation prompts, use `--data-key safety_eval`
for JSON objects and set `--max-new-tokens 128`. Task scores and harmful rate
are computed by the task evaluator and external safety judge on the exported
responses.

## Numerical checks

```bash
python -m pip install -e '.[test]'
pytest
```
