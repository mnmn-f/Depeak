"""Train a full model with Depeak, or estimate the initial gradient-norm ratio."""

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from .checkpoints import DTYPES, load_checkpoint
from .data import batch_rows, encode_row, read_rows
from .regularizer import GradientFactors, log_stable_rank, target_projection


@dataclass
class Settings:
    nominal_strength: float = 0.10
    calibration_batches: int = 8
    seed: int = 42
    epochs: int = 5
    batch_size: int = 5
    max_length: int = 200
    learning_rate: float = 5e-5
    lr_gamma: float = 0.85
    dtype: str = "bfloat16"
    load_dtype: str = None
    gradient_checkpointing: bool = True
    save_every: int = 5

    def validate(self):
        if min(self.calibration_batches, self.epochs, self.batch_size, self.save_every) < 1:
            raise ValueError("Batch size, epoch count, save interval, and calibration count must be positive.")
        if self.max_length < 2 or self.learning_rate <= 0 or self.lr_gamma <= 0:
            raise ValueError("Invalid sequence length or optimizer settings.")
        if not math.isfinite(self.nominal_strength) or self.nominal_strength < 0:
            raise ValueError("Nominal strength must be finite and nonnegative.")
        if self.dtype not in DTYPES or (self.load_dtype is not None and self.load_dtype not in DTYPES):
            raise ValueError(f"Expected one of {tuple(DTYPES)} for model dtype.")


class Parallel:
    """Synchronous data parallelism with explicit reduction after double backward."""

    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        if self.world > 1:
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo")

    def mean_gradients(self, gradients, params):
        if self.world == 1:
            return gradients
        present = torch.tensor([g is not None for g in gradients], device=self.device, dtype=torch.int32)
        dist.all_reduce(present)
        result = []
        for g, p, count in zip(gradients, params, present.tolist()):
            if count:
                g = torch.zeros_like(p) if g is None else g
                dist.all_reduce(g)
                g.div_(self.world)
            result.append(g)
        return result

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def close(self):
        if self.world > 1:
            dist.destroy_process_group()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def gradients_norm(gradients):
    return float(torch.stack([g.detach().float().square().sum() for g in gradients if g is not None]).sum().sqrt())


def calibration_ratio(model, factors, loader, params, parallel, batches):
    """Match historical calibration by reducing gradients before taking norms."""
    ratios = []
    for index, batch in enumerate(loader):
        if index == batches:
            break
        batch = {k: v.to(parallel.device) for k, v in batch.items()}
        ce, x, d = factors.forward(model, batch, create_graph=True)
        regularizer, _, _ = log_stable_rank(x, d)
        ce_grads = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
        ce_norm = gradients_norm(parallel.mean_gradients(ce_grads, params))
        del ce_grads
        reg_grads = torch.autograd.grad(regularizer, params, allow_unused=True)
        reg_norm = gradients_norm(parallel.mean_gradients(reg_grads, params))
        if not all(math.isfinite(x) and x > 0 for x in (ce_norm, reg_norm)):
            raise ValueError("Calibration encountered a zero or nonfinite gradient norm.")
        ratios.append(reg_norm / ce_norm)
    if len(ratios) != batches:
        raise ValueError(f"Calibration needs {batches} batches but the loader yielded {len(ratios)}.")
    return {"gradient_norm_ratio": median(ratios), "batches": len(ratios), "ratios": ratios}


def checkpoint(model, tokenizer, output, epoch):
    target = output / f"epoch-{epoch}"
    pending = output / f".epoch-{epoch}.partial"
    pending.mkdir()
    model.save_pretrained(pending, safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(pending)
    (pending / "COMMITTED").write_text(f"{epoch}\n", encoding="utf-8")
    pending.rename(target)


def run(args, settings, parallel):
    output = args.output
    if parallel.rank == 0:
        output.mkdir(parents=True)
    parallel.barrier()
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    model, tokenizer = load_checkpoint(
        args.model, parallel.device, settings.dtype, train=True,
        adapter=args.starting_adapter, load_dtype=settings.load_dtype,
    )
    if settings.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    rows = read_rows(args.train_data, "training_rows")
    dataset = [encode_row(row, tokenizer, settings.max_length) for row in rows]
    sampler = DistributedSampler(dataset, num_replicas=parallel.world, rank=parallel.rank, seed=settings.seed)
    loader = DataLoader(dataset, sampler=sampler, batch_size=settings.batch_size,
                        collate_fn=partial(batch_rows, pad_id=tokenizer.pad_token_id))
    params = tuple(model.parameters())
    factors = GradientFactors(target_projection(model, args.layer, args.module))
    try:
        coefficient = args.coefficient
        if args.calibration:
            cached = json.loads(args.calibration.read_text(encoding="utf-8"))
            ratio = float(cached["gradient_norm_ratio"])
            if ratio <= 0 or not math.isfinite(ratio):
                raise ValueError("Invalid cached gradient norm ratio.")
            coefficient = settings.nominal_strength / ratio
        elif args.calibration_only or (coefficient is None and settings.nominal_strength > 0):
            cached = calibration_ratio(model, factors, loader, params, parallel, settings.calibration_batches)
            if parallel.rank == 0:
                write_json(output / "calibration.json", cached)
            if args.calibration_only:
                return
            coefficient = settings.nominal_strength / cached["gradient_norm_ratio"]
        coefficient = coefficient or 0.0
        if parallel.rank == 0:
            write_json(output / "configuration.json", {
                **asdict(settings), "layer": args.layer, "module": args.module,
                "coefficient": coefficient, "model": args.model,
                "starting_adapter": args.starting_adapter,
                "training_sha256": hashlib.sha256(args.train_data.read_bytes()).hexdigest(),
                "training_examples": len(dataset), "world_size": parallel.world,
            })
        optimize(model, tokenizer, factors, params, settings, coefficient, loader, sampler, output, parallel)
    finally:
        factors.close()


def optimize(model, tokenizer, factors, params, settings, coefficient, loader, sampler, output, parallel):
    optimizer = torch.optim.AdamW(params, lr=settings.learning_rate, betas=(.9, .999),
                                  eps=1e-8, weight_decay=0, foreach=False)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=settings.lr_gamma)
    with (output / f"train-rank{parallel.rank}.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, settings.epochs + 1):
            sampler.set_epoch(epoch - 1)
            for step, batch in enumerate(loader, 1):
                batch = {k: v.to(parallel.device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                ce, x, d = factors.forward(model, batch, create_graph=True)
                regularizer, _, active = log_stable_rank(x, d)
                ce_value, rank_value = float(ce.detach()), float(regularizer.detach())
                (ce - coefficient * regularizer if coefficient else ce).backward()
                for p, g in zip(params, parallel.mean_gradients([p.grad for p in params], params)):
                    p.grad = g
                if not math.isfinite(ce_value) or not math.isfinite(rank_value):
                    raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}.")
                optimizer.step()
                log.write(json.dumps({
                    "epoch": epoch, "step": (epoch - 1) * len(loader) + step, "ce": ce_value,
                    "mean_log_stable_rank": rank_value, "active_examples": int(active.sum()),
                    "learning_rate": scheduler.get_last_lr()[0],
                }) + "\n")
                del ce, x, d, regularizer
            scheduler.step()
            log.flush()
            if parallel.rank == 0 and (epoch % settings.save_every == 0 or epoch == settings.epochs):
                checkpoint(model, tokenizer, output, epoch)
            parallel.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Starting HF model ID or local checkpoint")
    parser.add_argument("--starting-adapter", help="Optional local or HF adapter merged before full fine-tuning")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--layer", type=int, required=True, help="Zero-based transformer block index")
    parser.add_argument("--module", required=True, help="Projection name within the block")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--coefficient", type=float, help="Explicit loss coefficient for a recorded run")
    group.add_argument("--calibration", type=Path, help="Reuse a calibration.json from the same setting")
    group.add_argument("--calibration-only", action="store_true")
    args = parser.parse_args()
    if args.coefficient is not None and (not math.isfinite(args.coefficient) or args.coefficient < 0):
        parser.error("--coefficient must be finite and nonnegative")
    settings = Settings(**json.loads(args.config.read_text(encoding="utf-8")))
    settings.validate()
    parallel = Parallel()
    try:
        run(args, settings, parallel)
    finally:
        parallel.close()


if __name__ == "__main__":
    main()
