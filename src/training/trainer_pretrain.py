"""One optimizer step is shared by throughput calibration and WSD pretraining."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.data.pretrain_dataset import Shards
from src.model.gpt import GPTConfig, GPTForCausalLM, split_projection_names


class TrainingData:
    def __init__(self, root, seq, seed, signature):
        self.seq = seq
        self.shards = {}
        self.order = {}
        self.cursors = {"A": 0, "B": 0}
        self.inventory = {"seed": seed, "seq": seq, "tokenizer": signature}
        for i, phase in enumerate(("A", "B")):
            directory = Path(root) / phase
            if not (directory / "manifest.json").exists():
                continue
            shards = Shards(directory)
            if shards.manifest["tokenizer"] != signature:
                raise ValueError(f"Tokenizer mismatch in {directory}")
            self.shards[phase] = shards
            self.inventory[phase] = [
                (s["file"], s["tokens"]) for s in shards.manifest["shards"]
            ]
            n = (int(shards.ends[-1]) - 1) // seq if len(shards.ends) else 0
            self.order[phase] = np.random.default_rng(seed + i).permutation(n)

    def check_budget(self, target, global_tokens):
        if global_tokens % self.seq:
            raise ValueError("global_tokens must be divisible by sequence length")
        for phase, tokens in phase_budget(target, global_tokens).items():
            if math.ceil(tokens / self.seq) > len(self.order.get(phase, ())):
                raise ValueError(
                    f"Insufficient Phase {phase} data for {tokens:,} tokens"
                )

    def batch(self, phase, rows, device):
        start = self.cursors[phase]
        blocks = self.order[phase][start : start + rows]
        if len(blocks) != rows:
            raise ValueError(f"Phase {phase} exhausted at block {start}")
        windows = [
            self.shards[phase].window(int(block) * self.seq, self.seq)
            for block in blocks
        ]
        cuda = torch.device(device).type == "cuda"
        host = torch.empty((2, rows, self.seq), dtype=torch.long, pin_memory=cuda)
        for dest, part in zip(host, zip(*windows, strict=True), strict=True):
            np.stack(part, out=dest.numpy(), casting="safe")
        self.cursors[phase] += rows
        x, y = host.to(device, non_blocking=cuda).unbind()
        return x, y


def phase_budget(target, global_tokens):
    steps = math.ceil(target / global_tokens)
    a = (4 * steps // 5) * global_tokens
    return {"A": a, "B": target - a}


def step_phase(step, steps):
    return "A" if step < 4 * steps // 5 else "B"


def wsd_lr(step, steps, peak):
    warmup = max(1, steps // 50)
    if step < warmup:
        return peak * (step + 1) / warmup
    boundary = 4 * steps // 5
    if step < boundary:
        return peak
    progress = (step - boundary + 1) / (steps - boundary)
    return 1e-5 + (peak - 1e-5) * (1 + math.cos(math.pi * progress)) / 2


def training_model(arch, precision):
    model = GPTForCausalLM(arch).cuda()
    if precision == "fp8":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        # Keep the tied vocabulary projection in BF16 for both training and export.
        convert_to_float8_training(
            model,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=lambda layer, name: name != "head",
        )
    elif precision != "bf16":
        raise ValueError(f"Unsupported training precision: {precision}")
    return model


def decays(name, p):
    return p.ndim >= 2 and name not in ("embed.weight", "position.weight")


def make_optimizer(model, lr):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            group = decay if decays(name, p) else no_decay
            group.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.1},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=next(model.parameters()).is_cuda,
    )


def head_loss(weight, hidden, targets):
    hidden, targets = hidden.flatten(0, 1), targets.flatten()
    if hidden.is_cuda:
        from liger_kernel.transformers.functional import (
            liger_fused_linear_cross_entropy,
        )

        return liger_fused_linear_cross_entropy(
            hidden, weight, targets, reduction="sum", accum_dtype=torch.float32
        )

    # Native reference for CPU training. Recompute each small head in backward.
    from torch.utils.checkpoint import checkpoint

    def chunk(h, y):
        return F.cross_entropy(F.linear(h, weight).float(), y, reduction="sum")

    rows = max(1, min(1024, hidden.numel() // weight.size(0)))
    return sum(
        checkpoint(chunk, h, y, use_reentrant=False)
        for h, y in zip(hidden.split(rows), targets.split(rows), strict=True)
    )


def loss_sum(model, x, y):
    hidden, _ = model.hidden_states(x)
    return head_loss(model.head.weight, hidden, y)


def compiled_loss(model):
    # Liger already fuses the head and CE. Compile only the fixed-shape backbone.
    encode = torch.compile(model.hidden_states, dynamic=False, fullgraph=True)

    def forward(model, x, y):
        hidden, _ = encode(x)
        return head_loss(model.head.weight, hidden, y)

    return forward


def validate_micro_batch(global_tokens, seq, micro):
    if micro < 1 or global_tokens % (seq * micro):
        raise ValueError("micro_batch_size must divide the global number of sequences")


def train_step(
    model,
    optimizer,
    data,
    phase,
    step_tokens,
    micro_batch,
    lr,
    device,
    forward=loss_sum,
):
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    remaining = step_tokens
    data_seconds = 0.0
    total_loss = torch.zeros((), device=device)
    while remaining:
        n = min(remaining, micro_batch * data.seq)
        start = time.perf_counter()
        x, y = data.batch(phase, math.ceil(n / data.seq), device)
        data_seconds += time.perf_counter() - start
        if n % data.seq:
            y[-1, n % data.seq :] = -100
        # Preserve the compiled shape on the final partial optimizer step.
        missing = micro_batch - x.size(0)
        if missing:
            x = F.pad(x, (0, 0, 0, missing))
            y = F.pad(y, (0, 0, 0, missing), value=-100)
        with torch.autocast(
            device_type=torch.device(device).type,
            dtype=torch.bfloat16,
            enabled=torch.device(device).type == "cuda",
        ):
            loss = forward(model, x, y) / step_tokens
        loss.backward()
        total_loss += loss.detach()
        remaining -= n
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    if not total_loss.isfinite().item():
        raise FloatingPointError("Non-finite training loss")
    optimizer.step()
    return {
        "phase": phase,
        "tokens": step_tokens,
        "loss": total_loss.item(),
        "grad_norm": norm.item(),
        "data_seconds": data_seconds,
    }


def save_latest(path, model, optimizer, data, done_steps, cfg):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(model.config),
            "optimizer": optimizer.state_dict(),
            "steps": done_steps,
            "config": cfg,
            "cursors": data.cursors,
            "inventory": data.inventory,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state()
            if next(model.parameters()).is_cuda
            else None,
        },
        tmp,
    )
    tmp.replace(path)


def pack_legacy_adam(model, optimizer, weights, saved):
    # Old AdamW IDs followed named_parameters order within each decay group.
    names = [
        n for n in weights if n != "head.weight" or not model.config.tie_embeddings
    ]
    old = {}
    result = optimizer.state_dict()
    for group_index, decay in enumerate((True, False)):
        group = saved["param_groups"][group_index]
        old_names = [n for n in names if decays(n, weights[n]) == decay]
        old.update(
            (n, saved["state"].get(i))
            for n, i in zip(old_names, group["params"], strict=True)
        )
        ids = result["param_groups"][group_index]["params"]
        result["param_groups"][group_index] = {**group, "params": ids}
        new_names = [n for n, p in model.named_parameters() if decays(n, p) == decay]
        for name, index in zip(new_names, ids, strict=True):
            parts = [old[n] for n in split_projection_names(name)]
            if all(part is None for part in parts):
                continue
            if any(part is None for part in parts) or any(
                part["step"] != parts[0]["step"] for part in parts
            ):
                raise ValueError(f"Inconsistent legacy AdamW steps for {name}")
            result["state"][index] = {
                k: v
                if k == "step" or len(parts) == 1
                else torch.cat([part[k] for part in parts])
                for k, v in parts[0].items()
            }
    return result


def load_latest(path, model, optimizer, data, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (
        state["config"] != cfg
        or state["inventory"] != data.inventory
        or state["model_config"] != asdict(model.config)
    ):
        raise ValueError(
            "Training configuration or shard inventory differs from checkpoint"
        )
    model.load_state_dict(state["model"])
    saved = state["optimizer"]
    if "blocks.0.attn.q.weight" in state["model"]:
        saved = pack_legacy_adam(model, optimizer, state["model"], saved)
    optimizer.load_state_dict(saved)
    data.cursors.update(state["cursors"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["steps"]


def tokenizer_signature():
    return hashlib.sha256(
        Path("checkpoints/tokenizer/tokenizer.json").read_bytes()
    ).hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=Path("configs/pretrain_main.yaml"))
    cli.add_argument(
        "--latest", type=Path, default=Path("checkpoints/pretrain/latest.pt")
    )
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if not cfg.get("model") or not cfg.get("target_tokens"):
        cli.error(
            "Choose a model and token budget after reviewing the throughput probe"
        )
    torch.manual_seed(cfg["seed"])
    arch = GPTConfig(**yaml.safe_load(Path(cfg["model"]).read_text()))
    validate_micro_batch(
        cfg["global_tokens"], arch.max_seq_len, cfg["micro_batch_size"]
    )
    data = TrainingData(
        "data/processed", arch.max_seq_len, cfg["seed"], tokenizer_signature()
    )
    target, global_tokens, peak = (
        cfg["target_tokens"],
        cfg["global_tokens"],
        cfg["peak_lr"],
    )
    data.check_budget(target, global_tokens)
    model = training_model(arch, cfg["precision"])
    optimizer = make_optimizer(model, peak)
    steps = math.ceil(target / global_tokens)
    start = load_latest(args.latest, model, optimizer, data, cfg) if args.resume else 0
    forward = compiled_loss(model)
    for step in range(start, steps):
        phase = step_phase(step, steps)
        lr = wsd_lr(step, steps, peak)
        metrics = train_step(
            model,
            optimizer,
            data,
            phase,
            min(global_tokens, target - step * global_tokens),
            cfg["micro_batch_size"],
            lr,
            "cuda",
            forward,
        )
        print(json.dumps({"step": step + 1, "lr": lr, **metrics}), flush=True)
        if (step + 1) % 1000 == 0 or step + 1 == steps:
            save_latest(args.latest, model, optimizer, data, step + 1, cfg)


if __name__ == "__main__":
    main()
