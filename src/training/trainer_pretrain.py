"""One optimizer step is shared by throughput calibration and WSD pretraining."""

import argparse
import hashlib
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from src.data.pretrain_dataset import Shards
from src.eval.validation import validation_metrics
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


def snapshot_steps(target, global_tokens):
    steps = math.ceil(target / global_tokens)
    schedule = {}
    for threshold, name in (
        (2_500_000_000, "2.5B"),
        (5_000_000_000, "5B"),
        (7_500_000_000, "7.5B"),
    ):
        if threshold <= target:
            schedule.setdefault(math.ceil(threshold / global_tokens), []).append(name)
    schedule.setdefault(steps, []).append("final")
    # Five distinct, evenly spaced updates in the last fifth of Phase B.
    b_steps = steps - 4 * steps // 5
    tail = math.ceil(b_steps / 5)
    n = min(5, tail)
    for i in range(n):
        step = steps - tail + 1 + round(i * (tail - 1) / max(n - 1, 1))
        schedule.setdefault(step, []).append(f"soup-{i + 1:02}")
    return schedule


def save_snapshots(directory, names, model, inventory, steps, tokens_seen):
    if not names:
        return
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{name}.pt" for name in names]
    existing = next((p for p in paths if p.exists()), None)
    if existing is None:
        tmp = paths[0].with_suffix(".tmp")
        # A prior interruption can leave a read-only temporary hard link here.
        tmp.unlink(missing_ok=True)
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": asdict(model.config),
                "inventory": inventory,
                "steps": steps,
                "tokens_seen": tokens_seen,
            },
            tmp,
        )
        tmp.chmod(0o444)
        os.link(tmp, paths[0])
        tmp.unlink()
        existing = paths[0]
    for path in paths:
        if not path.exists():
            os.link(existing, path)


def prepare_log(path, checkpoint_step):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return
    if checkpoint_step is None:
        raise FileExistsError(f"Training log already exists: {path}. Use --resume.")
    # Discard updates after the last committed checkpoint and any torn final line.
    tmp = path.with_suffix(".tmp")
    with path.open("rb") as src, tmp.open("wb") as dest:
        for line in src:
            if not line.endswith(b"\n"):
                break
            if json.loads(line)["step"] <= checkpoint_step:
                dest.write(line)
    tmp.replace(path)


def rolling_rate(window, tokens, seconds, steady):
    if not steady:
        window.clear()
        return None
    window.append((tokens, seconds))
    if len(window) == window.maxlen:
        return sum(n for n, _ in window) / sum(s for _, s in window)
    return None


def log_event(file, writer, event, step, **values):
    row = {"event": event, "step": step, **values}
    line = json.dumps(row, allow_nan=False)
    file.write(line + "\n")
    file.flush()
    print(line, flush=True)
    for key, value in values.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f"{event}/{key}", value, step)
        elif isinstance(value, dict):
            for metric, score in value.items():
                writer.add_scalar(f"{event}/{key}/{metric}", score, step)
    writer.flush()


def main():
    from torch._dynamo.utils import counters
    from torch.utils.tensorboard import SummaryWriter

    cli = argparse.ArgumentParser()
    cli.add_argument("--config", type=Path, default=Path("configs/pretrain_main.yaml"))
    cli.add_argument(
        "--latest", type=Path, default=Path("checkpoints/pretrain/latest.pt")
    )
    cli.add_argument("--data-root", type=Path, default=Path("data/processed"))
    cli.add_argument("--output-dir", type=Path, default=Path("outputs"))
    cli.add_argument(
        "--stop-after",
        type=int,
        help="Checkpoint and exit at this absolute optimizer step",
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
    target, global_tokens, peak = (
        cfg["target_tokens"],
        cfg["global_tokens"],
        cfg["peak_lr"],
    )
    micro = cfg["micro_batch_size"]
    validate_micro_batch(global_tokens, arch.max_seq_len, micro)
    steps = math.ceil(target / global_tokens)
    end = steps if args.stop_after is None else min(steps, args.stop_after)
    eval_every, save_every = cfg.get("eval_every", 500), cfg.get("save_every", 250)
    if min(end, eval_every, save_every) <= 0:
        cli.error("Training length and intervals must be positive")
    signature = tokenizer_signature()
    data = TrainingData(args.data_root, arch.max_seq_len, cfg["seed"], signature)
    data.check_budget(target, global_tokens)
    heldout = {lang: Shards(args.data_root / f"val_{lang}") for lang in ("en", "zh")}
    for lang, split in heldout.items():
        if split.manifest["tokenizer"] != signature:
            raise ValueError(f"Tokenizer mismatch in val_{lang}")

    snapshots = args.latest.parent / "snapshots"
    log_path = args.output_dir / "logs/pretrain_main.jsonl"
    if not args.resume and (
        args.latest.exists() or any(snapshots.glob("*.pt")) or log_path.exists()
    ):
        cli.error(
            "Run artifacts already exist. Use --resume or choose fresh destinations."
        )
    model = training_model(arch, cfg["precision"])
    optimizer = make_optimizer(model, peak)
    start = load_latest(args.latest, model, optimizer, data, cfg) if args.resume else 0
    schedule = snapshot_steps(target, global_tokens)
    # The rolling checkpoint is committed first, so any interrupted snapshot write
    # can be finished directly from its exact weights before the next update.
    save_snapshots(
        snapshots,
        schedule.get(start, []),
        model,
        data.inventory,
        start,
        min(target, start * global_tokens),
    )
    prepare_log(log_path, start if args.resume else None)
    forward = compiled_loss(model)
    window = deque(maxlen=5)
    graphs = 0
    with (
        log_path.open("a") as file,
        SummaryWriter(
            log_dir=str(args.output_dir / "tb/pretrain"),
            purge_step=start + 1 if args.resume else None,
        ) as writer,
    ):
        for step in range(start, end):
            done = step + 1
            seen = min(target, done * global_tokens)
            tokens = seen - step * global_tokens
            lr = wsd_lr(step, steps, peak)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = counters["stats"]["unique_graphs"]
            clock = time.perf_counter()
            try:
                metrics = train_step(
                    model,
                    optimizer,
                    data,
                    step_phase(step, steps),
                    tokens,
                    micro,
                    lr,
                    "cuda",
                    forward,
                )
            except (FloatingPointError, RuntimeError) as exc:
                log_event(
                    file,
                    writer,
                    "breaker",
                    done,
                    reason=str(exc),
                    tokens_seen=step * global_tokens,
                )
                raise
            torch.cuda.synchronize()
            seconds = time.perf_counter() - clock
            new_graphs = counters["stats"]["unique_graphs"] - before
            graphs += new_graphs
            # First update also materializes Adam state and warms up kernels.
            steady = step > start and not new_graphs and tokens == global_tokens
            rate = rolling_rate(window, tokens, seconds, steady)
            log_event(
                file,
                writer,
                "train",
                done,
                tokens_seen=seen,
                seconds=seconds,
                tokens_s=tokens / seconds,
                rolling_tokens_s=rate,
                lr=lr,
                graphs=graphs,
                peak_GB=torch.cuda.max_memory_allocated() / 1e9,
                peak_reserved_GB=torch.cuda.max_memory_reserved() / 1e9,
                **metrics,
            )
            if rate is not None and rate < 16000:
                reason = f"Five full steady updates below 16000 tokens/s: {rate:.1f}"
                log_event(
                    file, writer, "breaker", done, reason=reason, rolling_tokens_s=rate
                )
                raise RuntimeError(reason)
            if done % eval_every == 0 or done == steps:
                evaluated = {}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for lang, split in heldout.items():
                        byte_count = sum(s["bytes"] for s in split.manifest["shards"])
                        try:
                            evaluated[lang] = validation_metrics(
                                model, split.parts, byte_count, "cuda", micro, forward
                            )
                        except FloatingPointError as exc:
                            log_event(
                                file,
                                writer,
                                "breaker",
                                done,
                                reason=f"val_{lang}: {exc}",
                            )
                            raise
                log_event(
                    file, writer, "validation", done, tokens_seen=seen, **evaluated
                )
            names = schedule.get(done, [])
            if done % save_every == 0 or done == end or names:
                save_latest(args.latest, model, optimizer, data, done, cfg)
                save_snapshots(snapshots, names, model, data.inventory, done, seen)
                log_event(
                    file,
                    writer,
                    "checkpoint",
                    done,
                    tokens_seen=seen,
                    path=str(args.latest),
                    snapshots=names,
                )


if __name__ == "__main__":
    main()
