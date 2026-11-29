"""Count unique weights on the meta device; no GPU memory allocation."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn

from src.model.gpt import GPTConfig, GPTForCausalLM


def count(config):
    with torch.device("meta"):
        model = GPTForCausalLM(config)
    groups = {"embedding": 0, "attention": 0, "mlp": 0, "norm": 0, "untied_head": 0}
    for name, p in model.named_parameters():
        if name.startswith(("embed.", "position.")):
            group = "embedding"
        elif "norm" in name:
            group = "norm"
        elif ".attn." in name:
            group = "attention"
        elif name.startswith("head."):
            group = "untied_head"
        else:
            group = "mlp"
        groups[group] += p.numel()
    total = sum(groups.values())
    linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
    # Two matmuls per causal attention pair; backward costs roughly twice forward.
    forward = 2 * linear + 2 * config.n_layers * config.d_model * (
        config.max_seq_len + 1
    )
    return {
        "total": total,
        "non_embedding": total - groups["embedding"],
        "components": groups,
        "percent": {k: round(100 * v / total, 3) for k, v in groups.items()},
        "forward_flops_per_token": forward,
        "training_flops_per_token": 3 * forward,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        p.stem: count(GPTConfig(**yaml.safe_load(p.read_text())))
        for p in sorted(Path("configs").glob("model_*.yaml"))
    }
    output = json.dumps(result, indent=2) + "\n"
    print(output, end="")
    if args.output:
        args.output.write_text(output)
