"""Run the matched 350M-token Phase 3 architecture comparison."""

import gc
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from src.data.pretrain_dataset import Shards
from src.eval.hf_wrapper import ScratchConfig, ScratchLM
from src.eval.run_benchmarks import validation_metrics
from src.model.gpt import GPTConfig
from src.training.trainer_pretrain import (
    TrainingData,
    compiled_loss,
    make_optimizer,
    tokenizer_signature,
    train_step,
    training_model,
    wsd_lr,
)

PILOT = Path("data/processed/ablation_pilot")
OUTPUT = Path("outputs/ablation.json")
FIGURE = Path("report/figures/ablation_gpt2_vs_modern.png")
TOKENIZER = Path("checkpoints/tokenizer")
TARGET = 350_000_000
GLOBAL_TOKENS = 262_144
MICRO = 64
SEED = 601
PEAK_LR = 4.5e-4


def save(report):
    tmp = OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUTPUT)


def validation_samples(signature):
    tok = Tokenizer.from_file(str(TOKENIZER / "tokenizer.json"))
    samples = {}
    for lang in ("en", "zh"):
        directory = Path("data/processed") / f"val_{lang}"
        data = Shards(directory)
        if data.manifest["tokenizer"] != signature:
            raise ValueError(f"Tokenizer mismatch in {directory}")
        docs = json.loads((directory / "reference.json").read_text())[:16]
        encoded = tok.encode_batch(docs, add_special_tokens=False)
        ids = np.concatenate([np.array([*doc.ids, 0], dtype="<u2") for doc in encoded])
        if not np.array_equal(ids, data.parts[0][: len(ids)]):
            raise ValueError(f"Validation source text differs from {directory}")
        samples[lang] = (ids, sum(len(doc.encode("utf-8")) for doc in docs))
    return samples


def train(arch, report, samples, data):
    torch.manual_seed(SEED)
    data.cursors["A"] = 0
    n = math.ceil(TARGET / arch.max_seq_len)
    if arch.max_seq_len != data.seq or len(data.order["A"]) < n:
        raise ValueError(
            "The architectures must use the same complete shuffled training slice"
        )
    model = training_model(arch, "bf16")
    opt = make_optimizer(model, PEAK_LR)
    forward = compiled_loss(model)
    steps = math.ceil(TARGET / GLOBAL_TOKENS)
    name = arch.arch_type
    row = report["models"][name] = {
        "tokens": 0,
        "config": asdict(arch),
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation": [],
        "benchmarks": {},
    }
    train_seconds = 0.0

    def validate():
        record = {"tokens": row["tokens"]}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for lang, (ids, bytes_) in samples.items():
                record[lang] = validation_metrics(model, [ids], bytes_, "cuda")
        model.train()
        row["validation"].append(record)
        print(json.dumps({"arch": name, "validation": record}), flush=True)
        save(report)

    validate()
    warmup = 0.0
    for step in range(steps):
        tokens = min(GLOBAL_TOKENS, TARGET - row["tokens"])
        start = time.monotonic()
        metrics = train_step(
            model,
            opt,
            data,
            "A",
            tokens,
            MICRO,
            wsd_lr(step, steps, PEAK_LR),
            "cuda",
            forward,
        )
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        train_seconds += elapsed
        if step == 0:
            warmup = elapsed
        row.update(
            tokens=row["tokens"] + tokens,
            train_seconds=train_seconds,
            train_tokens_s=(row["tokens"] + tokens) / train_seconds,
        )
        if step > 0:
            row["steady_tokens_s"] = (row["tokens"] - GLOBAL_TOKENS) / (
                train_seconds - warmup
            )
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            print(
                json.dumps(
                    {
                        "arch": name,
                        "step": step + 1,
                        "total_tokens": row["tokens"],
                        "tokens_s": row["train_tokens_s"],
                        **metrics,
                    }
                ),
                flush=True,
            )
            save(report)
        if (step + 1) % 250 == 0 or step + 1 == steps:
            validate()
    if row["tokens"] != TARGET or data.cursors["A"] != n:
        raise RuntimeError(
            "The training token count or final data cursor differs from target"
        )
    from transformers import AutoTokenizer

    with torch.device("meta"):
        wrapper = ScratchLM(ScratchConfig(gpt=asdict(arch)))
    wrapper.model = model.cpu().eval()
    folder = Path("checkpoints/ablation") / name
    wrapper.save_pretrained(folder, save_original_format=False)
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(folder)
    row["checkpoint"] = str(folder)
    save(report)


def benchmark(report):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    for name, row in report["models"].items():
        lm = HFLM(
            pretrained=row["checkpoint"],
            backend="causal",
            device="cuda",
            dtype="bfloat16",
            batch_size=4,
        )
        for shots, tasks in (
            (0, ["hellaswag", "piqa", "arc_easy"]),
            (5, ["ceval-valid_computer_architecture"]),
        ):
            result = simple_evaluate(
                model=lm,
                tasks=tasks,
                num_fewshot=shots,
                limit=128,
                log_samples=False,
                bootstrap_iters=0,
            )
            for task in tasks:
                record = result["results"][task]
                row["benchmarks"][task] = {
                    "acc,none": float(record["acc,none"]),
                    "shots": shots,
                    "limit": 128,
                    "n_samples": result["n-samples"][task],
                }
            print(
                json.dumps({"arch": name, "benchmarks": row["benchmarks"]}), flush=True
            )
            save(report)
        del lm
        gc.collect()
        torch.cuda.empty_cache()


def plot(report):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    for i, lang in enumerate(("en", "zh")):
        for j, metric in enumerate(("loss", "bpb")):
            ax = axes[i, j]
            for name, row in report["models"].items():
                values = row["validation"]
                ax.plot(
                    [v["tokens"] / 1e6 for v in values],
                    [v[lang][metric] for v in values],
                    marker="o",
                    label=name,
                )
            ax.set_title(f"{lang.upper()} validation {metric.upper()}")
            ax.set_xlabel("Training tokens (millions)")
            ax.set_ylabel(
                "Nats per token" if metric == "loss" else "Bits per UTF-8 byte"
            )
            ax.grid(alpha=0.25)
    axes[0, 0].legend()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=180)
    plt.close(fig)


def main():
    signature = tokenizer_signature()
    samples = validation_samples(signature)
    data = TrainingData(PILOT, 1024, SEED, signature)
    report = {
        "target_tokens_per_model": TARGET,
        "global_tokens": GLOBAL_TOKENS,
        "micro_batch_size": MICRO,
        "seed": SEED,
        "precision": "bf16",
        "peak_lr": PEAK_LR,
        "tokenizer": signature,
        "pilot": str(PILOT),
        "training_shards": data.inventory["A"],
        "validation_sample": {
            lang: {
                "documents": 16,
                "text_tokens": int(np.count_nonzero(ids)),
                "bytes": bytes_,
            }
            for lang, (ids, bytes_) in samples.items()
        },
        "models": {},
    }
    print(json.dumps(report), flush=True)
    for config in ("gpt2", "modern"):
        arch = GPTConfig(
            **yaml.safe_load(Path(f"configs/model_ablation_{config}.yaml").read_text())
        )
        train(arch, report, samples, data)
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    benchmark(report)
    plot(report)
    report["figure"] = str(FIGURE)
    save(report)


if __name__ == "__main__":
    main()
