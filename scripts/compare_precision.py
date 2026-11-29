"""Measure optimized candidates or compare 594M precision on matched batches."""

import argparse
import gc
import json
import math
from pathlib import Path
from statistics import mean

import torch
import yaml

from scripts.benchmark_throughput import GLOBAL_TOKENS, NET_HOURS, PEAK_LR, measure
from src.data.download_pretrain import write_json
from src.model.gpt import GPTConfig
from src.training.trainer_pretrain import (
    TrainingData,
    compiled_loss,
    make_optimizer,
    tokenizer_signature,
    train_step,
    training_model,
)

SPEEDUP_GATE = 1.2
MICRO = 4


def short_run(precision):
    """200 matched AdamW updates, four real 2048-token sequences per update."""
    arch = GPTConfig(**yaml.safe_load(Path("configs/model_main_600m.yaml").read_text()))
    data = TrainingData("data/processed", arch.max_seq_len, 601, tokenizer_signature())
    torch.manual_seed(601)
    model = training_model(arch, precision)
    opt = make_optimizer(model, PEAK_LR)
    forward = compiled_loss(model)
    trace = []
    for i in range(200):
        row = train_step(
            model,
            opt,
            data,
            "A",
            arch.max_seq_len * MICRO,
            MICRO,
            PEAK_LR,
            "cuda",
            forward,
        )
        trace.append({"loss": row["loss"], "grad_norm": row["grad_norm"]})
        if (i + 1) % 25 == 0:
            print(f"stability {precision} {i + 1}/200", flush=True)
    return trace


def compare_traces(bf, fp):
    if len(bf) != 200 or len(fp) != 200:
        raise ValueError("The stability comparison requires 200 paired steps")
    finite = all(
        math.isfinite(r[k])
        for trace in (bf, fp)
        for r in trace
        for k in ("loss", "grad_norm")
    )
    if not finite:
        return {"steps": 200, "all_finite": False, "passed": False}
    bf_mean, fp_mean = [mean(r["loss"] for r in trace[-20:]) for trace in (bf, fp)]
    delta = abs(fp_mean - bf_mean)
    bf_peak, fp_peak = [max(r["grad_norm"] for r in trace) for trace in (bf, fp)]
    ratio = fp_peak / bf_peak
    return {
        "steps": 200,
        "seed": 601,
        "micro_batch": MICRO,
        "tokens_per_step": MICRO * 2048,
        "all_finite": finite,
        "last20_mean_loss_bf16": bf_mean,
        "last20_mean_loss_fp8": fp_mean,
        "abs_delta_of_last20_means": delta,
        "last20_mean_abs_pairwise_delta": mean(
            abs(a["loss"] - b["loss"]) for a, b in zip(bf[-20:], fp[-20:], strict=True)
        ),
        "peak_grad_norm_bf16": bf_peak,
        "peak_grad_norm_fp8": fp_peak,
        "peak_grad_norm_ratio": ratio,
        "passed": delta <= 0.03 and ratio <= 2.0,
        "bf16": bf,
        "fp8": fp,
    }


def stability_check(runs):
    speedup = runs["600m_fp8"]["tokens_s"] / runs["600m_bf16"]["tokens_s"]
    result = {
        "model": "600m",
        "speedup": speedup,
        "speedup_gate_exclusive": SPEEDUP_GATE,
        "max_last20_mean_loss_delta": 0.03,
        "max_peak_grad_norm_ratio": 2.0,
        "fp8_eligible": False,
    }
    if speedup > SPEEDUP_GATE:
        try:
            bf = short_run("bf16")
            torch.compiler.reset()
            gc.collect()
            torch.cuda.empty_cache()
            fp = short_run("fp8")
            result["stability"] = compare_traces(bf, fp)
            result["fp8_eligible"] = result["stability"]["passed"]
        except (FloatingPointError, RuntimeError) as exc:
            # Numerical failure triggers BF16 fallback. Infrastructure errors must surface.
            if "non-finite" not in str(exc).lower() and not isinstance(
                exc, FloatingPointError
            ):
                raise
            result["stability"] = {
                "passed": False,
                "all_finite": False,
                "error": str(exc),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stability-only",
        action="store_true",
        help="Reuse measured 594M throughput and run the updated acceptance test",
    )
    args = parser.parse_args()
    if torch.cuda.mem_get_info()[0] < 80_000_000_000:
        raise SystemExit("Exclusive GPU required")
    output = Path("outputs/optimized_probe.json")
    if args.stability_only:
        runs = json.loads(output.read_text())["candidates"]
        result = stability_check(runs)
        write_json(Path("outputs/594m_stability.json"), result)
        print("FP8 eligible:", result["fp8_eligible"], flush=True)
        return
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
        result = stability_check(runs)
        report.update(
            fp8_speedup=result["speedup"], fp8_eligible=result["fp8_eligible"]
        )
        if "stability" in result:
            report["stability"] = result["stability"]
        write_json(output, report)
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
