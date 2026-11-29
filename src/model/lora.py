import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LowRankUpdate(nn.Module):
    def __init__(self, weight, out_features, r, alpha, dropout):
        super().__init__()
        self.A = nn.Parameter(weight.new_empty(r, weight.size(1)))
        self.B = nn.Parameter(weight.new_zeros(out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return F.linear(F.linear(self.dropout(x), self.A), self.B) * self.scale


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout, parts=None):
        super().__init__()
        self.base = base
        # Each logical projection keeps its own rank, dropout and adapter file key.
        self.parts = nn.ModuleDict(
            {
                key: LowRankUpdate(base.weight, width, r, alpha, dropout)
                for key, width in (parts or {"linear": base.out_features}).items()
            }
        )

    def forward(self, x):
        deltas = [part(x) for part in self.parts.values()]
        return self.base(x) + (
            torch.cat(deltas, dim=-1) if len(deltas) > 1 else deltas[0]
        )


def projections(model):
    for block in model.blocks:
        yield block.attn, "qkv", dict(zip("qkv", block.attn.qkv_sizes))
        yield block.attn, "o", {"o": model.config.d_model}
        if hasattr(block, "gate_up"):
            yield block, "gate_up", dict.fromkeys(("gate", "up"), model.config.d_ff)
        else:
            yield block, "up", {"up": model.config.d_ff}
        yield block, "down", {"down": model.config.d_model}


def inject_lora(model, r=16, alpha=32, dropout=0.05):
    model.requires_grad_(False)
    model.adapter_config = {"r": r, "alpha": alpha, "dropout": dropout}
    for parent, name, parts in projections(model):
        layer = LoRALinear(getattr(parent, name), r, alpha, dropout, parts)
        setattr(parent, name, layer.train(model.training))
    return model


def adapter_parameters(model):
    for name, layer in model.named_modules():
        if isinstance(layer, LoRALinear):
            parent = name.rpartition(".")[0]
            for key, part in layer.parts.items():
                yield f"{parent}.{key}.A", part.A
                yield f"{parent}.{key}.B", part.B


def save_adapter(model, path):
    weights = {n: p.detach().cpu() for n, p in adapter_parameters(model)}
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({"config": model.adapter_config, "weights": weights}, tmp)
    tmp.replace(path)


def load_adapter(model, path):
    adapter = torch.load(path, map_location="cpu", weights_only=True)
    inject_lora(model, **adapter["config"])
    with torch.no_grad():
        for n, p in adapter_parameters(model):
            p.copy_(adapter["weights"][n])
    return model


@torch.no_grad()
def merge_and_unload(model):
    for parent, name, _ in projections(model):
        layer = getattr(parent, name)
        if isinstance(layer, LoRALinear):
            start = 0
            for part in layer.parts.values():
                end = start + part.B.size(0)
                layer.base.weight[start:end].add_(
                    (part.B.float() @ part.A.float()) * part.scale
                )
                start = end
            setattr(parent, name, layer.base)
    return model
