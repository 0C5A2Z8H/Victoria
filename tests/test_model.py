import pytest
import torch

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


def test_lora_nonzero_merge_and_reload(tmp_path):
    from src.model.lora import load_adapter, save_adapter

    torch.manual_seed(4)
    model = GPTForCausalLM(tiny()).eval()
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
    load_adapter(clone, tmp_path / "adapter.pt")
    clone.eval()
    assert torch.allclose(clone(ids).logits, expected)
    merge_and_unload(model)
    assert (model(ids).logits - expected).abs().max() < 1e-5
