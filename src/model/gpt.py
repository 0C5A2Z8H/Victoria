"""Two decoder architectures with one training and generation interface."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    arch_type: str = "modern_gpt"
    vocab_size: int = 49152
    max_seq_len: int = 2048
    d_model: int = 1280
    n_layers: int = 30
    n_heads: int = 20
    n_kv_heads: int = 4
    d_ff: int = 3584
    rope_theta: float = 100000.0
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.arch_type not in {"modern_gpt", "classic_gpt2"}:
            raise ValueError(self.arch_type)
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("Incompatible attention dimensions")
        if self.arch_type == "classic_gpt2" and self.n_heads != self.n_kv_heads:
            raise ValueError("Classic attention requires equal Q and KV head counts")


KVCache = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def split_projection_names(name):
    """Legacy parameter names in the row order of a packed projection."""
    module, _, field = name.rpartition(".")
    parent, separator, projection = module.rpartition(".")
    names = {"qkv": ("q", "k", "v"), "gate_up": ("gate", "up")}.get(projection)
    return (
        tuple(f"{parent}{separator}{key}.{field}" for key in names)
        if names
        else (name,)
    )


class Output(NamedTuple):
    logits: torch.Tensor
    loss: torch.Tensor | None
    past_key_values: KVCache | None


class RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), 1e-6).to(
            x.dtype
        )


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        dim = c.d_model // c.n_heads
        classic = c.arch_type == "classic_gpt2"
        kv_width = c.n_kv_heads * dim
        self.qkv_sizes = (c.d_model, kv_width, kv_width)
        self.qkv = nn.Linear(c.d_model, sum(self.qkv_sizes), bias=classic)
        self.o = nn.Linear(c.d_model, c.d_model, bias=classic)
        if not classic:
            self.q_norm = RMSNorm(dim)
            self.k_norm = RMSNorm(dim)

    def forward(self, x, rope, past, mask):
        batch, seq, _ = x.shape
        dim = self.c.d_model // self.c.n_heads
        q, k, v = self.qkv(x).split(self.qkv_sizes, dim=-1)
        q = q.view(batch, seq, self.c.n_heads, dim).transpose(1, 2)
        k = k.view(batch, seq, self.c.n_kv_heads, dim).transpose(1, 2)
        v = v.view(batch, seq, self.c.n_kv_heads, dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = rotate(self.q_norm(q), cos, sin)
            k = rotate(self.k_norm(k), cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=mask is None and past is None,
            enable_gqa=self.c.n_heads != self.c.n_kv_heads,
        )
        return self.o(y.transpose(1, 2).reshape(batch, seq, -1)), (k, v)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        classic = c.arch_type == "classic_gpt2"
        norm = nn.LayerNorm if classic else RMSNorm
        self.attn_norm = norm(c.d_model)
        self.ff_norm = norm(c.d_model)
        self.attn = Attention(c)
        if classic:
            self.up = nn.Linear(c.d_model, c.d_ff)
        else:
            self.gate_up = nn.Linear(c.d_model, 2 * c.d_ff, bias=False)
        self.down = nn.Linear(c.d_ff, c.d_model, bias=classic)

    def forward(self, x, rope, past, mask):
        y, cache = self.attn(self.attn_norm(x), rope, past, mask)
        x = x + y
        h = self.ff_norm(x)
        if hasattr(self, "gate_up"):
            gate, up = self.gate_up(h).chunk(2, dim=-1)
            y = F.silu(gate) * up
        else:
            y = F.gelu(self.up(h), approximate="tanh")
        return x + self.down(y), cache


class GPTForCausalLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        classic = c.arch_type == "classic_gpt2"
        self.position = nn.Embedding(c.max_seq_len, c.d_model) if classic else None
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        if not classic and not self.embed.weight.is_meta:
            self.reset_rope(self.embed.weight.device)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = (nn.LayerNorm if classic else RMSNorm)(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        if c.tie_embeddings:
            self.head.weight = self.embed.weight
            self.register_load_state_dict_post_hook(self._retie_embeddings)

    @staticmethod
    def _retie_embeddings(module, incompatible_keys):
        module.head.weight = module.embed.weight

    def reset_rope(self, device):
        c = self.config
        dim = c.d_model // c.n_heads
        inv_freq = c.rope_theta ** (
            -torch.arange(0, dim, 2, device=device).float() / dim
        )
        angles = (
            torch.arange(c.max_seq_len, device=device)[:, None] * inv_freq
        ).repeat(1, 2)
        self.rope_cos, self.rope_sin = angles.cos(), angles.sin()

    def _load_from_state_dict(self, state_dict, prefix, *args):
        for i in range(self.config.n_layers):
            projections = ["attn.qkv.weight"]
            if self.config.arch_type == "classic_gpt2":
                projections.append("attn.qkv.bias")
            else:
                projections.append("gate_up.weight")
            for projection in projections:
                packed = f"{prefix}blocks.{i}.{projection}"
                keys = split_projection_names(packed)
                if packed not in state_dict and all(key in state_dict for key in keys):
                    state_dict[packed] = torch.cat(
                        [state_dict.pop(key) for key in keys]
                    )
        super()._load_from_state_dict(state_dict, prefix, *args)

    def hidden_states(
        self,
        input_ids,
        past_key_values=None,
        use_cache=False,
        attention_mask=None,
    ):
        c = self.config
        seq = input_ids.size(1)
        start = 0 if not past_key_values else past_key_values[0][0].size(-2)
        if start + seq > c.max_seq_len:
            raise ValueError("Context exceeds max_seq_len")
        pos = None
        mask = None
        if attention_mask is not None or (start and seq > 1):
            steps = torch.arange(start, start + seq, device=input_ids.device)
            mask = torch.arange(start + seq, device=steps.device) <= steps[:, None]
            if attention_mask is not None:
                mask = mask[None, None, :, :] & attention_mask[:, None, None, :].bool()
                pos = attention_mask.long().cumsum(-1)[:, -seq:].sub(1).clamp_min(0)
        x = self.embed(input_ids)
        rope = None
        if self.position is not None:
            if pos is None:
                pos = torch.arange(start, start + seq, device=input_ids.device)
            x = x + self.position(pos)
        else:
            if self.rope_cos is None:  # Meta-device checkpoint construction.
                self.reset_rope(x.device)
            dtype = (
                torch.get_autocast_dtype(x.device.type)
                if torch.is_autocast_enabled(x.device.type)
                else x.dtype
            )
            if pos is None:
                rope = tuple(
                    t[start : start + seq].to(dtype)
                    for t in (self.rope_cos, self.rope_sin)
                )
            else:
                rope = tuple(
                    t[pos].unsqueeze(1).to(dtype)
                    for t in (self.rope_cos, self.rope_sin)
                )
        cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(
                x, rope, None if not past_key_values else past_key_values[i], mask
            )
            if use_cache:
                cache.append(kv)
        return self.norm(x), tuple(cache) if use_cache else None

    def forward(
        self,
        input_ids,
        labels=None,
        past_key_values=None,
        use_cache=False,
        attention_mask=None,
    ):
        x, cache = self.hidden_states(
            input_ids, past_key_values, use_cache, attention_mask
        )
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, self.config.vocab_size).float(),
                labels[:, 1:].reshape(-1),
            )
        return Output(logits, loss, cache)
