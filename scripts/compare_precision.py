"""Compare one additional candidate with the recorded 594M BF16 baseline."""

import argparse
import gc
import json
from pathlib import Path
from statistics import mean

import torch
import yaml

from scripts.benchmark_throughput import GLOBAL_TOKENS, LEARNING_RATE, measure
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
    opt = make_optimizer(model, LEARNING_RATE["600m"])
    trace = []
    for i in range(200):
        row = train_step(
            model, opt, data, "A", arch.max_seq_len, 1, LEARNING_RATE["600m"], "cuda"
        )
        trace.append({"loss": row["loss"], "grad_norm": row["grad_norm"]})
        if (i + 1) % 50 == 0:
            print(f"stability {precision} {i + 1}/200", flush=True)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=["fp8", "411m"])
    args = parser.parse_args()
    if torch.cuda.mem_get_info()[0] < 80_000_000_000:
        raise SystemExit("This comparison needs the exclusive GPU window")
    fp8 = args.candidate == "fp8"
    size = "600m" if fp8 else "411m"
    precision = "fp8" if fp8 else "bf16"
    # FP8 peak covers tensor-core GEMMs; attention and the tied head stay BF16.
    run = measure(
        size, 296 if fp8 else 148, precision=precision, initial_micro=18 if fp8 else 22
    )
    out = Path("outputs") / f"compare_{args.candidate}.json"
    baseline = json.loads(Path("outputs/throughput.json").read_text())["candidates"][
        "600m"
    ]["tokens_s"]
    report = {
        "model": size,
        "precision": precision,
        "global_tokens": GLOBAL_TOKENS,
        "run": run,
        "594m_bf16_tokens_s": baseline,
        "speedup": run["tokens_s"] / baseline,
    }
    if fp8:
        import torchao

        report.update(
            torchao=torchao.__version__, recipe="tensorwise", fp8_accepted=False
        )
    write_json(out, report)
    print(json.dumps(report), flush=True)
    if not fp8 or report["speedup"] <= 1.3:
        return
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    bf = short_run("bf16")
    torch.cuda.empty_cache()
    fp = short_run("fp8")
    delta = mean(v["loss"] for v in fp[-20:]) - mean(v["loss"] for v in bf[-20:])
    grad_ratio = max(v["grad_norm"] for v in fp) / max(v["grad_norm"] for v in bf)
    report["stability"] = {
        "tokens_per_step": 2048,
        "steps": 200,
        "bf16": bf,
        "fp8": fp,
        "last20_mean_loss_delta": delta,
        "peak_grad_norm_ratio": grad_ratio,
    }
    report["fp8_accepted"] = delta <= 0.05 and grad_ratio <= 2
    write_json(out, report)
    print(
        f"loss delta={delta:.4f}, peak grad ratio={grad_ratio:.3f}, accepted={report['fp8_accepted']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
