"""Measure complete BF16 training steps after warmup on an exclusive RTX 6000D."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import yaml

from scripts.count_params import count
from src.data.download_pretrain import write_json
from src.model.gpt import GPTConfig
from src.training.trainer_pretrain import (
    TrainingData,
    loss_sum,
    make_optimizer,
    phase_budget,
    tokenizer_signature,
    train_step,
    training_model,
)

GLOBAL_TOKENS = 524288
NET_SECONDS = 94.5 * 3600
LEARNING_RATE = {"411m": 4.5e-4, "600m": 4.5e-4, "760m": 4e-4}


def select_model(runs):
    projections = {
        size: int(row["tokens_s"] * NET_SECONDS) for size, row in runs.items()
    }
    size = "760m" if projections["760m"] >= 15_000_000_000 else "600m"
    target = projections[size]
    if size == "760m":
        target = min(target, 18_000_000_000)
    budgets = phase_budget(target, GLOBAL_TOKENS)
    return {
        "model": f"configs/model_main_{size}.yaml",
        "precision": "bf16",
        "target_tokens": target,
        "global_tokens": GLOBAL_TOKENS,
        "micro_batch_size": runs[size]["micro_batch_size"],
        "peak_lr": LEARNING_RATE[size],
        "seed": 601,
        "wall_hours": 105,
        "net_hours": 94.5,
        "prepare_tokens": {
            phase: (n * 105 + 99) // 100 for phase, n in budgets.items()
        },
    }


def measure(size, peak_tflops, *, precision="bf16", initial_micro=4):
    arch = GPTConfig(
        **yaml.safe_load(Path(f"configs/model_main_{size}.yaml").read_text())
    )
    data = TrainingData("data/processed", arch.max_seq_len, 601, tokenizer_signature())
    torch.manual_seed(601)
    model = training_model(arch, precision)
    opt = make_optimizer(model, LEARNING_RATE[size])
    forward = torch.compile(loss_sum)

    def step(tokens, micro):
        return train_step(
            model, opt, data, "A", tokens, micro, LEARNING_RATE[size], "cuda", forward
        )

    # Materialize Adam state first. Two microbatches include gradients during accumulation.
    micro = initial_micro
    train_step(model, opt, data, "A", arch.max_seq_len, 1, LEARNING_RATE[size], "cuda")
    lower, upper = 1, GLOBAL_TOKENS // arch.max_seq_len
    probes = []
    while lower <= upper:
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        fixed = torch.cuda.memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        try:
            step(2 * micro * arch.max_seq_len, micro)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1e9
        except torch.OutOfMemoryError:
            peak = None
        probes.append({"micro_batch_size": micro, "peak_GB": peak})
        print(json.dumps({"candidate": size, "probe": probes[-1]}), flush=True)
        if peak is not None and 65 <= peak <= 75:
            break
        if peak is None or peak > 75:
            upper = micro - 1
        else:
            lower = micro + 1
        estimate = (
            round(micro * (70 - fixed) / max(1, peak - fixed))
            if peak is not None
            else (lower + upper) // 2
        )
        micro = min(upper, max(lower, estimate))
    else:
        raise RuntimeError(f"{size}: no microbatch in the 65–75 GB range: {probes}")

    # Compile the final partial microbatch, if needed, before starting the clock.
    step(GLOBAL_TOKENS, micro)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"{size} {precision} warmup complete; timing full steps", flush=True)
    started = time.perf_counter()
    elapsed = data_seconds = 0.0
    steps = 0
    while elapsed < 150:
        metrics = step(GLOBAL_TOKENS, micro)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        steps += 1
        data_seconds += metrics["data_seconds"]
        print(
            f"{size} {precision} step={steps} seconds={elapsed:.3f} tokens={steps * GLOBAL_TOKENS}",
            flush=True,
        )
    rate = steps * GLOBAL_TOKENS / elapsed
    peak = torch.cuda.max_memory_allocated() / 1e9
    if not 65 <= peak <= 75:
        raise RuntimeError(
            f"{size} measured peak {peak:.2f} GB outside the tuning range"
        )
    return {
        "precision": precision,
        "micro_batch_size": micro,
        "peak_GB": peak,
        "peak_reserved_GB": torch.cuda.max_memory_reserved() / 1e9,
        "seconds": elapsed,
        "steps": steps,
        "tokens": steps * GLOBAL_TOKENS,
        "tokens_s": rate,
        "projected_tokens": int(rate * NET_SECONDS),
        "mfu": rate * count(arch)["training_flops_per_token"] / (peak_tflops * 1e12),
        "data_seconds": data_seconds,
        "last_loss": metrics["loss"],
        "last_grad_norm": metrics["grad_norm"],
        "probes": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--peak-tflops",
        type=float,
        default=148,
        help="BF16 reference peak, HPE S6W21C QuickSpecs",
    )
    args = parser.parse_args()
    free, total = torch.cuda.mem_get_info()
    if free < 80_000_000_000:
        raise SystemExit(
            f"Calibration requires an exclusive GPU, {free / 1e9:.1f} GB free"
        )
    report = {
        "device": torch.cuda.get_device_name(),
        "total_GB": total / 1e9,
        "torch": str(torch.__version__),
        "peak_reference_tflops": args.peak_tflops,
        "sample_seconds_per_candidate": 150,
        "global_tokens": GLOBAL_TOKENS,
        "candidates": {},
    }
    for size in ("600m", "760m"):
        report["candidates"][size] = measure(size, args.peak_tflops)
        write_json(Path("outputs/throughput.json"), report)
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    cfg = select_model(report["candidates"])
    path = Path("configs/pretrain_main.yaml")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    tmp.replace(path)
    print(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()
