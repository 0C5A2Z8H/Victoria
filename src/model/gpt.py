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
        self.q = nn.Linear(c.d_model, c.d_model, bias=classic)
        self.k = nn.Linear(c.d_model, c.n_kv_heads * dim, bias=classic)
        self.v = nn.Linear(c.d_model, c.n_kv_heads * dim, bias=classic)
        self.o = nn.Linear(c.d_model, c.d_model, bias=classic)
        if not classic:
            self.q_norm = RMSNorm(dim)
            self.k_norm = RMSNorm(dim)

    def forward(self, x, rope, past, mask):
        batch, seq, _ = x.shape
        dim = self.c.d_model // self.c.n_heads
        q = self.q(x).view(batch, seq, self.c.n_heads, dim).transpose(1, 2)
        k = self.k(x).view(batch, seq, self.c.n_kv_heads, dim).transpose(1, 2)
        v = self.v(x).view(batch, seq, self.c.n_kv_heads, dim).transpose(1, 2)
        if rope is not None:
            cos, sin = (part.to(q.dtype) for part in rope)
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
        self.up = nn.Linear(c.d_model, c.d_ff, bias=classic)
        self.down = nn.Linear(c.d_ff, c.d_model, bias=classic)
        self.gate = None if classic else nn.Linear(c.d_model, c.d_ff, bias=False)

    def forward(self, x, rope, past, mask):
        y, cache = self.attn(self.attn_norm(x), rope, past, mask)
        x = x + y
        h = self.ff_norm(x)
        y = self.up(h)
        y = (
            F.gelu(y, approximate="tanh")
            if self.gate is None
            else F.silu(self.gate(h)) * y
        )
        return x + self.down(y), cache


class GPTForCausalLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.d_model)
        classic = c.arch_type == "classic_gpt2"
        self.position = nn.Embedding(c.max_seq_len, c.d_model) if classic else None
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

    def forward(
        self,
        input_ids,
        labels=None,
        past_key_values=None,
        use_cache=False,
        attention_mask=None,
    ):
        c = self.config
        seq = input_ids.size(1)
        start = 0 if not past_key_values else past_key_values[0][0].size(-2)
        if start + seq > c.max_seq_len:
            raise ValueError("Context exceeds max_seq_len")
        steps = torch.arange(start, start + seq, device=input_ids.device)
        pos = steps[None, :]
        mask = None
        if attention_mask is not None or (start and seq > 1):
            mask = torch.arange(start + seq, device=steps.device) <= steps[:, None]
            if attention_mask is not None:
                mask = mask[None, None, :, :] & attention_mask[:, None, None, :].bool()
                pos = attention_mask.long().cumsum(-1)[:, -seq:].sub(1).clamp_min(0)
        x = self.embed(input_ids)
        rope = None
        if self.position is not None:
            x = x + self.position(pos)
        else:
            dim = c.d_model // c.n_heads
            inv_freq = c.rope_theta ** (
                -torch.arange(0, dim, 2, device=x.device).float() / dim
            )
            angles = (pos[:, :, None] * inv_freq).repeat(1, 1, 2)[:, None, :, :]
            rope = (angles.cos(), angles.sin())
        cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(
                x, rope, None if not past_key_values else past_key_values[i], mask
            )
            if use_cache:
                cache.append(kv)
        logits = self.head(self.norm(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, c.vocab_size).float(),
                labels[:, 1:].reshape(-1),
            )
        return Output(logits, loss, tuple(cache) if use_cache else None)
