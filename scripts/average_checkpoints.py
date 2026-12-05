"""Average CPU snapshots and select soup weights by mean EN/ZH validation BPB."""

import argparse
import json
from pathlib import Path

import torch

from src.data.pretrain_dataset import Shards
from src.eval.validation import validation_batch_size, validation_metrics
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.training.posttrain import autocast, digest, save_pt


def soup_inputs(directory):
    """The final optimizer update is also saved under the name soup-05."""
    final = directory / "final.pt"
    alias = directory / "soup-05.pt"
    if not alias.samefile(final):
        # An archive or a copy can preserve the checkpoint but lose the hard link.
        left = torch.load(alias, mmap=True, weights_only=True, map_location="cpu")
        right = torch.load(final, mmap=True, weights_only=True, map_location="cpu")
        a, b = left.pop("model"), right.pop("model")
        if (
            left != right
            or a.keys() != b.keys()
            or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a)
        ):
            raise ValueError(
                "soup-05.pt and final.pt must represent the same checkpoint"
            )
    paths = [directory / f"soup-{i:02}.pt" for i in range(1, 5)] + [final]
    files = [path.stat() for path in paths]
    if len({(f.st_dev, f.st_ino) for f in files}) != len(paths):
        raise ValueError("Soup needs five distinct snapshots")
    return paths


def grid(size):
    """Evaluate uniform, tail-focused, recency-weighted and final-only combinations."""
    yield [1 / size] * size
    if size == 5:
        yield [0.0, 0.0, 0.0, 0.5, 0.5]
        yield [0.0, 0.0, 1 / 3, 1 / 3, 1 / 3]
        yield [0.05, 0.1, 0.15, 0.3, 0.4]
        yield [0.1, 0.1, 0.1, 0.1, 0.6]
        yield [0.05, 0.05, 0.05, 0.05, 0.8]
        yield [0.0, 0.0, 0.0, 0.0, 1.0]
        return
    for final_share in (0.4, 0.6, 0.8, 1.0):
        yield [(1 - final_share) / (size - 1)] * (size - 1) + [final_share]


def blend(states, weights, tie_embeddings):
    template = states[-1]["model"]
    active = [(state["model"], w) for state, w in zip(states, weights, strict=True) if w]
    sd = {}
    for key, tensor in template.items():
        if tie_embeddings and key == "head.weight":
            continue
        if not tensor.is_floating_point():
            sd[key] = tensor
            continue
        acc = torch.zeros_like(tensor, dtype=torch.float32)
        for source, weight in active:
            acc.add_(source[key].float(), alpha=weight)
        sd[key] = acc
    if tie_embeddings:
        sd["head.weight"] = sd["embed.weight"]
    return sd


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
    for key, tensor in template.items():
        if not tensor.is_floating_point() and any(
            not torch.equal(s["model"][key], tensor) for s in states[:-1]
        ):
            raise ValueError(f"Non-floating buffers differ: {key}")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    best = float("inf")
    best_path = out / "final_soup_weighted.pt"
    for i, weights in enumerate(grid(len(states))):
        sd = blend(states, weights, cfg["tie_embeddings"])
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
    p.add_argument(
        "--batch-size", type=int, help="Override validation sequences per batch"
    )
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
                    batch_size=validation_batch_size(
                        args.device, model.config.max_seq_len, args.batch_size
                    ),
                )["bpb"]
                for split in splits
            ]

    soup(
        soup_inputs(args.snapshots),
        args.output_dir,
        signature,
        evaluate,
        args.report,
    )


if __name__ == "__main__":
    main()
