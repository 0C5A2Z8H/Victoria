import pytest
import torch
from torch.nn import functional as F

from src.model.gpt import GPTConfig, GPTForCausalLM
from src.model.lora import inject_lora, merge_and_unload


def tiny(arch="modern_gpt"):
    return GPTConfig(
        arch_type=arch,
        vocab_size=48,
        max_seq_len=32,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4 if arch == "classic_gpt2" else 2,
        d_ff=64,
    )


@pytest.mark.parametrize("arch", ["classic_gpt2", "modern_gpt"])
def test_cache_causal_and_backward(arch):
    torch.manual_seed(11)
    model = GPTForCausalLM(tiny(arch))
    ids = torch.randint(0, 48, (2, 9))
    full = model(ids, labels=ids)
    full.loss.backward()
    assert model.head.weight is model.embed.weight
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    for pieces in ((1,) * 9, (3, 2, 4)):
        cache = None
        logits = []
        for chunk in ids.split(pieces, dim=1):
            out = model(chunk, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            logits.append(out.logits)
        assert (torch.cat(logits, 1) - full.logits).abs().max() < 1e-4
    assert (model(ids[:, :4]).logits - full.logits[:, :4]).abs().max() < 1e-4


@pytest.mark.parametrize("arch", ["classic_gpt2", "modern_gpt"])
def test_lora_nonzero_merge_and_reload(tmp_path, arch):
    from src.model.lora import load_adapter, save_adapter

    torch.manual_seed(4)
    model = GPTForCausalLM(tiny(arch)).eval()
    import copy

    clone = copy.deepcopy(model)
    ids = torch.randint(0, 48, (1, 5))
    before = model(ids).logits
    inject_lora(model, r=4, alpha=8)
    model.eval()
    assert torch.equal(model(ids).logits, before)
    for n, p in model.named_parameters():
        if n.endswith(".B"):
            torch.nn.init.normal_(p, std=0.02)
        assert p.requires_grad == n.endswith((".A", ".B"))
    expected = model(ids).logits
    assert not torch.allclose(expected, before)
    save_adapter(model, tmp_path / "adapter.pt")
    saved = torch.load(tmp_path / "adapter.pt", weights_only=True)["weights"]
    keys = ["attn.q", "attn.k", "attn.v", "attn.o", "up", "down"]
    if arch == "modern_gpt":
        keys.append("gate")
    assert set(saved) == {
        f"blocks.{i}.{name}.{factor}"
        for i in range(model.config.n_layers)
        for name in keys
        for factor in ("A", "B")
    }
    load_adapter(clone, tmp_path / "adapter.pt")
    clone.eval()
    assert torch.allclose(clone(ids).logits, expected)
    merge_and_unload(model)
    assert (model(ids).logits - expected).abs().max() < 1e-5


@pytest.mark.parametrize("arch", ["classic_gpt2", "modern_gpt"])
def test_load_split_projections_and_padded_hidden_states(arch):
    config = tiny(arch)
    model = GPTForCausalLM(config).eval()
    legacy = {}
    for name, param in model.state_dict().items():
        if ".attn.qkv." in name:
            kv = config.n_kv_heads * config.d_model // config.n_heads
            for key, part in zip("qkv", param.split((config.d_model, kv, kv))):
                legacy[name.replace(".qkv.", f".{key}.")] = part
        elif ".gate_up." in name:
            for key, part in zip(("gate", "up"), param.chunk(2)):
                legacy[name.replace(".gate_up.", f".{key}.")] = part
        else:
            legacy[name] = param
    assert "blocks.0.attn.qkv.weight" in model.state_dict()
    if arch == "modern_gpt":
        assert "blocks.0.gate_up.weight" in model.state_dict()
    with torch.device("meta"):
        loaded = GPTForCausalLM(config)
    loaded.load_state_dict(legacy, assign=True)
    loaded.to("cpu")
    assert loaded.head.weight is loaded.embed.weight
    ids = torch.tensor([[0, 0, 5, 7, 3], [0, 8, 4, 6, 2]])
    mask = ids.ne(0)
    hidden, cache = loaded.hidden_states(
        ids[:, :-2], attention_mask=mask[:, :-2], use_cache=True
    )
    assert cache[0][0].shape == (
        2,
        config.n_kv_heads,
        3,
        config.d_model // config.n_heads,
    )
    rest, _ = loaded.hidden_states(
        ids[:, -2:], past_key_values=cache, attention_mask=mask
    )
    logits = loaded.head(torch.cat((hidden, rest), 1))
    torch.testing.assert_close(logits, model(ids, attention_mask=mask).logits)
    torch.testing.assert_close(logits[0, -3:], model(ids[:1, -3:]).logits[0])
    torch.testing.assert_close(model(ids).logits, unfused_logits(model, legacy, ids))


def unfused_logits(model, weights, ids):
    """Reference the independent Q/K/V and gate/up GEMMs in legacy checkpoints."""
    c = model.config
    dim = c.d_model // c.n_heads
    pos = torch.arange(ids.size(1))
    x = model.embed(ids)
    if model.position is not None:
        x = x + model.position(pos)
    else:
        freq = c.rope_theta ** (-torch.arange(0, dim, 2).float() / dim)
        angles = (pos[:, None] * freq).repeat(1, 2)

        def rotate(t):
            a, b = t.chunk(2, -1)
            return t * angles.cos() + torch.cat((-b, a), -1) * angles.sin()

    for i, block in enumerate(model.blocks):

        def linear(name, h, layer=i):
            key = f"blocks.{layer}.{name}"
            return F.linear(h, weights[key + ".weight"], weights.get(key + ".bias"))

        h = block.attn_norm(x)
        q, k, v = (
            linear(f"attn.{name}", h).unflatten(-1, (-1, dim)).transpose(1, 2)
            for name in "qkv"
        )
        if model.position is None:
            q, k = rotate(block.attn.q_norm(q)), rotate(block.attn.k_norm(k))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=c.n_heads != c.n_kv_heads
        )
        x = x + linear("attn.o", y.transpose(1, 2).flatten(2))
        h = block.ff_norm(x)
        up = linear("up", h)
        y = (
            F.gelu(up, approximate="tanh")
            if model.position is not None
            else F.silu(linear("gate", h)) * up
        )
        x = x + linear("down", y)
    return model.head(model.norm(x))


def test_fused_parameter_accounting_matches_all_published_models():
    import json
    from pathlib import Path

    import yaml

    from scripts.count_params import count

    published = json.loads(Path("outputs/model_parameters.json").read_text())
    for path in Path("configs").glob("model_*.yaml"):
        config = GPTConfig(**yaml.safe_load(path.read_text()))
        assert count(config) == published[path.stem]
