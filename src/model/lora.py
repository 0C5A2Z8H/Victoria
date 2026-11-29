import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(base.weight.new_empty(r, base.in_features))
        self.B = nn.Parameter(base.weight.new_zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return (
            self.base(x)
            + F.linear(F.linear(self.dropout(x), self.A), self.B) * self.scale
        )


def projections(model):
    for block in model.blocks:
        for name in ("q", "k", "v", "o"):
            yield block.attn, name
        for name in ("gate", "up", "down"):
            if getattr(block, name) is not None:
                yield block, name


def inject_lora(model, r=16, alpha=32, dropout=0.05):
    model.requires_grad_(False)
    model.adapter_config = {"r": r, "alpha": alpha, "dropout": dropout}
    for parent, name in projections(model):
        layer = LoRALinear(getattr(parent, name), r, alpha, dropout)
        setattr(parent, name, layer.train(model.training))
    return model


def save_adapter(model, path):
    weights = {
        n: p.detach().cpu()
        for n, p in model.named_parameters()
        if n.endswith((".A", ".B"))
    }
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save({"config": model.adapter_config, "weights": weights}, tmp)
    tmp.replace(path)


def load_adapter(model, path):
    adapter = torch.load(path, map_location="cpu", weights_only=True)
    inject_lora(model, **adapter["config"])
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith((".A", ".B")):
                p.copy_(adapter["weights"][n])
    return model


@torch.no_grad()
def merge_and_unload(model):
    for parent, name in projections(model):
        layer = getattr(parent, name)
        if isinstance(layer, LoRALinear):
            layer.base.weight.add_((layer.B.float() @ layer.A.float()) * layer.scale)
            setattr(parent, name, layer.base)
    return model
