"""Average CPU snapshots and select soup weights by mean EN/ZH validation BPB."""

import argparse
import json
from pathlib import Path

import torch

from src.data.pretrain_dataset import Shards
from src.eval.validation import validation_metrics
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.training.posttrain import autocast, digest, save_pt


def grid(size):
    # Search increasing allocations to the final checkpoint, including both endpoints.
    for final_share in (1 / size, 0.4, 0.6, 0.8, 1.0):
        yield [(1 - final_share) / (size - 1)] * (size - 1) + [final_share]


def soup(paths, out, signature, evaluate, report):
    states = [
        torch.load(p, mmap=True, map_location="cpu", weights_only=True) for p in paths
    ]
    base = states[-1]
    cfg = base["model_config"]
    template = base["model"]
    for path, state in zip(paths, states, strict=True):
        sd = state["model"]
        if state["inventory"]["tokenizer"] != signature or state["model_config"] != cfg:
            raise ValueError(f"Incompatible architecture/tokenizer: {path}")
        if sd.keys() != template.keys() or any(
            sd[k].shape != template[k].shape or sd[k].dtype != template[k].dtype
            for k in sd
        ):
            raise ValueError(f"Incompatible parameters: {path}")
        if cfg["tie_embeddings"] and not torch.equal(
            sd["embed.weight"], sd["head.weight"]
        ):
            raise ValueError(f"Tied embeddings differ: {path}")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    best = float("inf")
    best_path = out / "final_soup_weighted.pt"
    # Average the first five once. Every grid point is then a linear blend with final.
    other = {}
    for key, tensor in template.items():
        if cfg["tie_embeddings"] and key == "head.weight":
            continue
        if not tensor.is_floating_point():
            if any(not torch.equal(s["model"][key], tensor) for s in states[:-1]):
                raise ValueError(f"Non-floating buffers differ: {key}")
            other[key] = tensor
            continue
        acc = torch.zeros_like(tensor, dtype=torch.float32)
        for state in states[:-1]:
            acc.add_(state["model"][key])
        other[key] = acc.div_(len(states) - 1)
    for i, weights in enumerate(grid(len(states))):
        sd = {
            k: torch.lerp(t, template[k].float(), weights[-1])
            if t.is_floating_point()
            else t
            for k, t in other.items()
        }
        if cfg["tie_embeddings"]:
            sd["head.weight"] = sd["embed.weight"]
        candidate = {
            k: base[k]
            for k in ("model_config", "inventory", "steps", "tokens_seen")
            if k in base
        }
        candidate.update(model=sd, soup_weights=weights)
        en, zh = evaluate(candidate)
        mean = (en + zh) / 2
        if not torch.isfinite(torch.tensor([en, zh])).all():
            raise FloatingPointError("Nonfinite validation BPB")
        records.append(
            {"weights": weights, "en_bpb": en, "zh_bpb": zh, "mean_bpb": mean}
        )
        if i == 0:
            save_pt(out / "final_soup_uniform.pt", candidate)
        if mean < best:
            best = mean
            save_pt(best_path, candidate)
    result = {
        "inputs": [str(p) for p in paths],
        "comparisons": records,
        "selected": str(best_path),
        "winner": min(records, key=lambda r: r["mean_bpb"]),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(report)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--snapshots", type=Path, default=Path("checkpoints/pretrain/snapshots")
    )
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/soup"))
    p.add_argument("--report", type=Path, default=Path("outputs/model_soup.json"))
    p.add_argument("--tokenizer", type=Path, default=Path("checkpoints/tokenizer"))
    p.add_argument("--data-root", type=Path, default=Path("data/processed"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args(argv)
    signature = digest(args.tokenizer / "tokenizer.json")
    splits = [Shards(args.data_root / f"val_{lang}") for lang in ("en", "zh")]
    if any(split.manifest["tokenizer"] != signature for split in splits):
        raise ValueError("Held-out shard tokenizer differs from checkpoint tokenizer")

    def evaluate(state):
        model = GPTForCausalLM(GPTConfig(**state["model_config"]))
        model.load_state_dict(state["model"])
        model.to(args.device)
        with autocast(args.device):
            return [
                validation_metrics(
                    model,
                    split.parts,
                    sum(s["bytes"] for s in split.manifest["shards"]),
                    args.device,
                )["bpb"]
                for split in splits
            ]

    paths = [args.snapshots / f"soup-{i:02}.pt" for i in range(1, 6)]
    soup(
        [*paths, args.snapshots / "final.pt"],
        args.output_dir,
        signature,
        evaluate,
        args.report,
    )


if __name__ == "__main__":
    main()
