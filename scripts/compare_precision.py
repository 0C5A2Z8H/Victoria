"""Run the three optimized candidates and record their budgets for human selection."""

import gc
import json
from pathlib import Path
from statistics import mean

import torch
import yaml

from scripts.benchmark_throughput import GLOBAL_TOKENS, NET_HOURS, PEAK_LR, measure
from src.data.download_pretrain import write_json
from src.model.gpt import GPTConfig
from src.training.trainer_pretrain import (
    TrainingData,
    make_optimizer,
    tokenizer_signature,
    train_step,
    training_model,
)


def short_run(precision):
    """200 matched AdamW updates, one real 2048-token sequence per update."""
    arch = GPTConfig(**yaml.safe_load(Path("configs/model_main_600m.yaml").read_text()))
    data = TrainingData("data/processed", arch.max_seq_len, 601, tokenizer_signature())
    torch.manual_seed(601)
    model = training_model(arch, precision)
    opt = make_optimizer(model, PEAK_LR)
    trace = []
    for i in range(200):
        row = train_step(model, opt, data, "A", arch.max_seq_len, 1, PEAK_LR, "cuda")
        trace.append({"loss": row["loss"], "grad_norm": row["grad_norm"]})
        if (i + 1) % 50 == 0:
            print(f"stability {precision} {i + 1}/200", flush=True)
    return trace


def compare_traces(bf, fp):
    if len(bf) != 200 or len(fp) != 200:
        raise ValueError("The stability comparison requires 200 paired steps")
    differences = [abs(a["loss"] - b["loss"]) for a, b in zip(bf, fp, strict=True)]
    grad_ratio = max(v["grad_norm"] for v in fp) / max(v["grad_norm"] for v in bf)
    return {
        "steps": 200,
        "tokens_per_step": 2048,
        "max_abs_loss_delta": max(differences),
        "mean_abs_loss_delta": mean(differences),
        "peak_grad_norm_ratio": grad_ratio,
        "passed": max(differences) <= 0.05 and grad_ratio <= 2,
        "bf16": bf,
        "fp8": fp,
    }


def main():
    if torch.cuda.mem_get_info()[0] < 80_000_000_000:
        raise SystemExit("Exclusive GPU required")
    output = Path("outputs/optimized_probe.json")
    runs = {}
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "global_tokens": GLOBAL_TOKENS,
        "wall_hours": 155,
        "net_hours": NET_HOURS,
        "training_deadline": "2026-12-07T08:00:00+08:00",
        "candidates": runs,
    }
    for size, precision in (("600m", "bf16"), ("600m", "fp8"), ("411m", "bf16")):
        key = f"{size}_{precision}"
        try:
            row = measure(size, precision)
            if precision == "fp8":
                import torchao

                row.update(torchao=torchao.__version__, recipe="tensorwise")
        except (ImportError, RuntimeError, FloatingPointError) as exc:
            row = {"error": str(exc)}
            print(f"{key} failed: {exc}", flush=True)
        runs[key] = row
        write_json(output, report)
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    base, fp8 = runs["600m_bf16"], runs["600m_fp8"]
    if "tokens_s" in base and "tokens_s" in fp8:
        speedup = fp8["tokens_s"] / base["tokens_s"]
        report["fp8_speedup"] = speedup
        report["fp8_eligible"] = False
        write_json(output, report)
        if speedup > 1.3:
            try:
                bf = short_run("bf16")
                torch.cuda.empty_cache()
                fp = short_run("fp8")
                stability = compare_traces(bf, fp)
                report["stability"] = stability
                report["fp8_eligible"] = stability["passed"]
            except (FloatingPointError, RuntimeError) as exc:
                report["stability"] = {"passed": False, "error": str(exc)}
            write_json(output, report)
    # The trainer config and shard targets are set only after the user's decision.
    print(
        json.dumps(
            {
                key: {k: v for k, v in row.items() if k != "probes"}
                for key, row in runs.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
