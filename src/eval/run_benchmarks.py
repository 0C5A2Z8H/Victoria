"""Evaluate a saved local HF checkpoint, or export a tiny random model for a smoke run."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from src.data.pretrain_dataset import Shards
from src.eval.hf_wrapper import ScratchConfig, ScratchLM, export_native
from src.model.gpt import GPTConfig


@torch.inference_mode()
def validation_metrics(model, parts, byte_count, device):
    model.eval()
    nll = count = 0
    seq = model.config.max_seq_len
    # Predict the first real token from EOS and score each text token exactly once.
    for tokens in parts:
        for start in range(0, len(tokens), seq):
            target = torch.as_tensor(
                np.array(tokens[start : start + seq], dtype=np.int64), device=device
            )
            prefix = 0 if not start else int(tokens[start - 1])
            inputs = torch.cat([target.new_tensor([prefix]), target[:-1]])[None]
            logits = model(inputs).logits[0].float()
            nll += F.cross_entropy(
                logits, target, ignore_index=0, reduction="sum"
            ).item()
            count += (target != 0).sum().item()
    return {
        "loss": nll / count,
        "ppl": math.exp(nll / count),
        "bpb": nll / (math.log(2) * byte_count),
    }


def main():
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    cli = argparse.ArgumentParser()
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--create-smoke", action="store_true")
    cli.add_argument(
        "--export-from",
        type=Path,
        help="Export native trainer checkpoint into the HF checkpoint directory",
    )
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--tasks", nargs="+", default=["arc_easy"])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--shots", type=int, default=0)
    cli.add_argument("--validation", action="store_true")
    cli.add_argument("--output", type=Path, default=Path("outputs/lm_eval.json"))
    args = cli.parse_args()
    if args.export_from:
        export_native(args.export_from, args.checkpoint, "checkpoints/tokenizer")
        return
    if args.create_smoke:
        torch.manual_seed(601)
        c = GPTConfig(
            d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=512
        )
        ScratchLM(ScratchConfig(gpt=asdict(c))).save_pretrained(args.checkpoint)
        AutoTokenizer.from_pretrained("checkpoints/tokenizer").save_pretrained(
            args.checkpoint
        )
        return
    model = HFLM(
        pretrained=str(args.checkpoint),
        backend="causal",
        device=args.device,
        batch_size=1,
    )
    run = simple_evaluate(
        model=model,
        tasks=args.tasks,
        num_fewshot=args.shots,
        limit=args.limit,
        log_samples=False,
        bootstrap_iters=0,
    )
    report = {
        "tasks": run["results"],
        "n_samples": run["n-samples"],
        "limit": args.limit,
        "shots": args.shots,
    }
    if args.validation:
        signature = hashlib.sha256(
            (args.checkpoint / "tokenizer.json").read_bytes()
        ).hexdigest()
        for lang in ("en", "zh"):
            data = Shards(Path("data/processed") / f"val_{lang}")
            if data.manifest["tokenizer"] != signature:
                raise ValueError(f"Tokenizer mismatch in val_{lang}")
            byte_count = sum(item["bytes"] for item in data.manifest["shards"])
            report[lang] = validation_metrics(
                model.model.model, data.parts, byte_count, args.device
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
