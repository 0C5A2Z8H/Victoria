import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.eval.hf_wrapper import ScratchConfig, ScratchLM
from src.eval.run_benchmarks import validation_metrics
from src.model.gpt import GPTConfig


@pytest.mark.parametrize("arch", ["classic_gpt2", "modern_gpt"])
@pytest.mark.parametrize("save_original_format", [True, False])
def test_hf_export_generation_and_bpb(tmp_path, arch, save_original_format):
    from transformers import AutoModelForCausalLM

    c = GPTConfig(
        arch_type=arch,
        vocab_size=32,
        max_seq_len=12,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=2 if arch == "classic_gpt2" else 1,
        d_ff=32,
    )
    model = ScratchLM(ScratchConfig(gpt=asdict(c))).eval()
    ids = torch.tensor([[5, 6, 8]])
    logits = model(ids).logits
    model.save_pretrained(tmp_path, save_original_format=save_original_format)
    from safetensors import safe_open

    with safe_open(tmp_path / "model.safetensors", framework="pt") as state:
        key = "q" if save_original_format else "qkv"
        names = state.keys()
        assert f"model.blocks.0.attn.{key}.weight" in names
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(loaded(ids).logits, logits)
    if arch == "modern_gpt":
        # Exercise all positions after HF's meta-device construction.
        torch.testing.assert_close(
            loaded.model.rope_cos, model.model.rope_cos, rtol=0, atol=0
        )
        torch.testing.assert_close(
            loaded.model.rope_sin, model.model.rope_sin, rtol=0, atol=0
        )
    cache = loaded(ids[:, :2], use_cache=True).cache
    last = loaded(ids[:, 2:], cache=cache, use_cache=True)
    assert last.cache.get_seq_length() == 3
    torch.testing.assert_close(last.logits, logits[:, 2:])
    generated = loaded.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=3,
        do_sample=False,
        eos_token_id=None,
    )
    expected = ids
    for _ in range(3):
        expected = torch.cat(
            [expected, loaded(expected).logits[:, -1].argmax(-1, keepdim=True)], 1
        )
    assert torch.equal(generated, expected)
    tokens = np.array([5, 6, 0, 8, 0], dtype="<u2")
    metrics = validation_metrics(loaded.model, [tokens], 7, device="cpu")
    pred = loaded(torch.tensor([[0, 5, 6, 0, 8]])).logits[0].log_softmax(-1)
    nll = -(pred[0, 5] + pred[1, 6] + pred[3, 8]).item()
    assert abs(metrics["bpb"] - nll / math.log(2) / 7) < 1e-5


def test_native_export_logits(tmp_path):
    import hashlib

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.eval.hf_wrapper import export_native
    from src.model.gpt import GPTForCausalLM
    from src.tokenizer.train_tokenizer import train

    tok_dir = tmp_path / "tokenizer"
    tok = train(["小模型 native weights"], tok_dir, 300)
    c = GPTConfig(
        vocab_size=len(tok),
        max_seq_len=12,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
    )
    native = GPTForCausalLM(c).eval()
    source = tmp_path / "latest.pt"
    signature = hashlib.sha256((tok_dir / "tokenizer.json").read_bytes()).hexdigest()
    torch.save(
        {
            "model": native.state_dict(),
            "model_config": asdict(c),
            "inventory": {"tokenizer": signature},
        },
        source,
    )
    dest = tmp_path / "export"
    export_native(source, dest, tok_dir)
    restored = AutoModelForCausalLM.from_pretrained(dest).eval()
    ids = AutoTokenizer.from_pretrained(dest)("模型", return_tensors="pt").input_ids
    torch.testing.assert_close(restored(ids).logits, native(ids).logits)
