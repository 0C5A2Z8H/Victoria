"""Shared checkpoint, batching and optimization code for supervised and preference tuning."""

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer

from src.data.sft_dataset import collate
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.model.lora import LoRALinear, inject_lora, merge_and_unload, save_adapter
from src.training.trainer_pretrain import make_optimizer, prepare_log


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_pt(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_base(path, signature):
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    if state["inventory"]["tokenizer"] != signature:
        raise ValueError("Checkpoint tokenizer signature mismatch")
    config = GPTConfig(**state["model_config"])
    if config.tie_embeddings and not torch.equal(
        state["model"]["embed.weight"], state["model"]["head.weight"]
    ):
        raise ValueError("Checkpoint disagrees with tie_embeddings")
    model = GPTForCausalLM(config)
    model.load_state_dict(state["model"])
    return model, state["inventory"]


def arguments(dpo=False):
    p = argparse.ArgumentParser()
    for flag in ("checkpoint", "data-dir", "output-dir"):
        p.add_argument(f"--{flag}", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, default=1 if dpo else 2)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int, default=2 if dpo else 8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--weight-decay", type=float, default=0.0 if dpo else 0.01)
    p.add_argument("--neftune-alpha", type=float, default=0.0)
    if not dpo:
        p.add_argument("--lora-r", type=int, default=16)
        p.add_argument("--lora-alpha", type=float, default=32.0)
        p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--stop-after", type=int, help="Checkpoint and stop after this update"
    )
    return p


def batches(lengths, size, seed):
    order = list(range(len(lengths)))
    random.Random(seed).shuffle(order)
    result = []
    for start in range(0, len(order), 64 * size):
        block = sorted(order[start : start + 64 * size], key=lengths.__getitem__)
        result.extend(block[i : i + size] for i in range(0, len(block), size))
    random.Random(seed + 1).shuffle(result)
    return result


def batch_tensors(examples, pad_id, device):
    ids, labels = collate(examples, pad_id)
    # Each sample has its own row. Causality keeps right-padding outside every
    # supervised token's history; collate already assigns padding label -100.
    return ids.to(device), labels.to(device)


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def export_state_dict(model):
    """Build a standalone merged state dict without mutating live LoRA modules."""
    if not hasattr(model, "adapter_config"):
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}
    merged = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            weight = module.base.weight.detach().float().clone()
            start = 0
            for part in module.parts.values():
                end = start + part.B.size(0)
                weight[start:end].add_(
                    (part.B.detach().float() @ part.A.detach().float()) * part.scale
                )
                start = end
            merged[f"{name}.weight"] = weight.to(module.base.weight.dtype).cpu()
            if module.base.bias is not None:
                merged[f"{name}.bias"] = module.base.bias.detach().cpu()
    result = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if ".parts." not in k
        and not k.endswith(".base.weight")
        and not k.endswith(".base.bias")
    }
    result.update(merged)
    if model.config.tie_embeddings:
        result["head.weight"] = result["embed.weight"]
    return result


def register_neftune(model, alpha):
    if alpha <= 0:
        return None

    def hook(module, _inputs, output):
        if not module.training:
            return output
        scale = alpha / math.sqrt(output.size(1) * output.size(2))
        return output + torch.empty_like(output).uniform_(-scale, scale)

    return model.embed.register_forward_hook(hook)


def accumulate(model, objective, microbatches, device):
    numerator = 0.0
    denominator = 0
    for indices in microbatches:
        with autocast(device):
            loss, weight, _ = objective("train", indices)
        if len(microbatches) == 1:
            loss.backward()
            return loss.item()
        # SFT supplies the number of supervised tokens; DPO supplies pairs.
        (loss * weight).backward()
        numerator += loss.detach().item() * weight
        denominator += weight
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.div_(denominator)
    return numerator / denominator


def train(args, read_split, make_objective):
    """An objective returns mean loss, its denominator, and batch-mean diagnostics."""
    if min(args.epochs, args.batch_size, args.eval_every, args.grad_accum) < 1:
        raise ValueError(
            "epochs, batch-size, grad-accum and eval-every must be positive"
        )
    if args.weight_decay < 0 or args.neftune_alpha < 0:
        raise ValueError("weight-decay and neftune-alpha must be non-negative")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    log = out / "metrics.jsonl"
    latest = out / "latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists; use --resume")
    torch.manual_seed(args.seed)
    signature = digest(args.tokenizer / "tokenizer.json")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    model, inventory = load_base(args.checkpoint, signature)
    model.to(args.device)
    identity = {
        key: getattr(args, key)
        for key in (
            "epochs",
            "seed",
            "lr",
            "batch_size",
            "mode",
            "grad_accum",
            "weight_decay",
            "neftune_alpha",
        )
    }
    identity.update(tokenizer=signature, checkpoint=digest(args.checkpoint))
    splits = {}
    for split in ("train", "val"):
        path = args.data_dir / f"{split}.jsonl"
        identity[split] = digest(path)
        splits[split] = read_split(path, tok, model.config.max_seq_len)
        if not splits[split]:
            raise ValueError(f"No examples in {path}")
    if args.mode == "lora":
        if args.lora_r < 1 or args.lora_alpha <= 0 or not 0 <= args.lora_dropout < 1:
            raise ValueError("Invalid LoRA hyperparameters")
        identity.update(
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        inject_lora(
            model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout
        )
    if args.mode == "dpo":
        identity.update(beta=args.beta, nll_weight=args.nll_weight)
    objective, lengths = make_objective(args, model, tok, splits, identity)
    optimizer = make_optimizer(model, args.lr)
    for group in optimizer.param_groups:
        if group["weight_decay"]:
            group["weight_decay"] = args.weight_decay
    step = 0
    best_val_loss = float("inf")
    best_step = 0
    if args.resume:
        state = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
        state["identity"].setdefault("grad_accum", 1)
        state["identity"].setdefault("weight_decay", 0.1)
        state["identity"].setdefault("neftune_alpha", 0.0)
        if args.mode == "lora":
            state["identity"].setdefault("lora_r", 16)
            state["identity"].setdefault("lora_alpha", 32.0)
            state["identity"].setdefault("lora_dropout", 0.05)
        if state["identity"] != identity:
            raise ValueError("Incompatible resume data or training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        step = state["steps"]
        best_val_loss = state.get("best_val_loss", float("inf"))
        best_step = state.get("best_step", 0)
        del state
    prepare_log(log, step if args.resume else None)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fraction = trainable / sum(p.numel() for p in model.parameters())
    per_epoch = math.ceil(len(lengths["train"]) / (args.batch_size * args.grad_accum))
    total = per_epoch * args.epochs
    warmup = max(1, math.ceil(total * 0.05))
    val_batches = batches(lengths["val"], args.batch_size, args.seed)
    neftune = register_neftune(model, args.neftune_alpha)
    try:
        with SummaryWriter(str(out / "tensorboard"), purge_step=step + 1) as writer:
            for epoch in range(step // per_epoch, args.epochs):
                order = batches(lengths["train"], args.batch_size, args.seed + epoch)
                first_batch = (step % per_epoch) * args.grad_accum
                for start in range(first_batch, len(order), args.grad_accum):
                    group_batches = order[start : start + args.grad_accum]
                    model.train()
                    started = time.perf_counter()
                    step += 1
                    progress = (step - warmup) / max(1, total - warmup)
                    scale = (
                        step / warmup
                        if step <= warmup
                        else (1 + math.cos(math.pi * progress)) / 2
                    )
                    # A short smoke run still performs an update at the cosine endpoint.
                    lr = args.lr * max(0.01, scale)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    loss = accumulate(model, objective, group_batches, args.device)
                    grad = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                    metrics = {
                        "step": step,
                        "loss": loss,
                        "microbatches": len(group_batches),
                        "examples": sum(len(batch) for batch in group_batches),
                        "lr": lr,
                        "grad_norm": grad.item(),
                        "trainable_parameters": trainable,
                        "trainable_fraction": fraction,
                        "step_seconds": time.perf_counter() - started,
                        "peak_memory_bytes": torch.cuda.max_memory_allocated()
                        if args.device == "cuda"
                        else 0,
                    }
                    save = (
                        step % args.eval_every == 0
                        or step == total
                        or step == args.stop_after
                    )
                    if save:
                        model.eval()
                        sums = {}
                        count = 0
                        with torch.no_grad(), autocast(args.device):
                            for group in val_batches:
                                val_loss, weight, stats = objective("val", group)
                                for k, v in {"loss": val_loss.item(), **stats}.items():
                                    sums[k] = sums.get(k, 0.0) + weight * v
                                count += weight
                        metrics.update({f"val_{k}": v / count for k, v in sums.items()})
                        if metrics["val_loss"] < best_val_loss:
                            best_val_loss = metrics["val_loss"]
                            best_step = step
                            if args.mode == "lora":
                                save_adapter(model, out / "best_adapter.pt")
                            save_pt(
                                out / "best.pt",
                                {
                                    "model": export_state_dict(model),
                                    "model_config": asdict(model.config),
                                    "inventory": inventory,
                                    "steps": step,
                                    "val_loss": best_val_loss,
                                },
                            )
                        metrics.update(
                            best_val_loss=best_val_loss,
                            best_step=best_step,
                        )
                    if not all(math.isfinite(value) for value in metrics.values()):
                        raise FloatingPointError(metrics)
                    for k, v in metrics.items():
                        writer.add_scalar(k, v, step)
                    with log.open("a") as f:
                        f.write(json.dumps(metrics) + "\n")
                    if save:
                        save_pt(
                            latest,
                            {
                                "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(),
                                "steps": step,
                                "best_val_loss": best_val_loss,
                                "best_step": best_step,
                                "identity": identity,
                                "rng": torch.get_rng_state(),
                                "cuda_rng": torch.cuda.get_rng_state()
                                if args.device == "cuda"
                                else None,
                            },
                        )
                    if step == args.stop_after and step < total:
                        return
    finally:
        if neftune is not None:
            neftune.remove()
    if args.mode == "lora":
        save_adapter(model, out / "adapter.pt")
        merge_and_unload(model)
    save_pt(
        out / "final.pt",
        {
            "model": model.state_dict(),
            "model_config": asdict(model.config),
            "inventory": inventory,
            "steps": step,
            "best_step": best_step,
            "best_val_loss": best_val_loss,
        },
    )
