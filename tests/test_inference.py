import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from src.inference import generate
from src.inference.chat_cli import plan_trace
from src.inference.generate import (
    bench_rope,
    bench_speed,
    chat_prompt,
    load_model,
    stream_text,
    stream_tokens,
)
from src.model.gpt import GPTConfig, GPTForCausalLM


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(23)
    config = GPTConfig(
        vocab_size=32,
        d_model=16,
        n_heads=4,
        n_kv_heads=2,
        n_layers=2,
        d_ff=32,
        max_seq_len=32,
    )
    path = tmp_path / "tiny.pt"
    torch.save(
        {"model_config": asdict(config), "model": GPTForCausalLM(config).state_dict()},
        path,
    )
    return load_model(path)


def test_stream_cache_and_stops(model):
    prompt = [5, 7, 9]
    expected = list(stream_tokens(model, prompt, max_new_tokens=6, use_cache=False))
    assert len(expected) == 6
    assert list(stream_tokens(model, prompt, max_new_tokens=6)) == expected
    assert list(stream_tokens(model, prompt, stop_ids=[expected[0]])) == []
    assert (
        list(
            stream_tokens(
                model,
                prompt,
                temperature=1,
                top_k=1,
                repetition_penalty=1.0,
                max_new_tokens=6,
            )
        )
        == expected
    )
    with pytest.raises(ValueError):
        list(stream_tokens(model, [], top_p=0))
    assert (
        chat_prompt(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "secret"},
            ]
        )
        == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    )


def test_utf8_stream(monkeypatch, model):
    class Tokenizer:
        def get_vocab(self):
            return {"<|im_end|>": 2, "<|endoftext|>": 0}

        def encode(self, text, add_special_tokens):
            return [1]

        def decode(self, ids, **kw):
            return bytes(ids).decode(errors="replace")

    def tokens(*args, **kw):
        assert kw["stop_ids"] == {0, 2}
        yield from "a猫".encode()

    monkeypatch.setattr("src.inference.generate.stream_tokens", tokens)
    assert list(stream_text(model, Tokenizer(), "test")) == ["a", "猫"]


def test_benchmarks(model, tmp_path, monkeypatch):
    for lang in ("en", "zh"):
        path = tmp_path / f"val_{lang}"
        path.mkdir()
        np.arange(1, 18, dtype="<u2").tofile(path / "part.bin")
        (path / "manifest.json").write_text(
            json.dumps({"shards": [{"file": "part.bin", "tokens": 17, "bytes": 20}]})
        )
    validate = generate.validation_metrics
    batches = []

    def checked_validation(*args, batch_size):
        batches.append(batch_size)
        return validate(*args, batch_size=batch_size)

    monkeypatch.setattr(generate, "validation_metrics", checked_validation)
    report = bench_rope(model, tmp_path, (8, 16), batch_size=2)
    assert batches == [2] * 4
    assert model.config.max_seq_len == 32
    assert report["16"]["zh"]["tokens"] == 17
    assert report["8"]["en"]["ppl"] > 1
    timing = bench_speed(model, [1, 2, 3], 4)
    for key in ("cached", "uncached"):
        assert (
            timing[key]["prefill_tokens_s"] > 0 and timing[key]["decode_tokens_s"] > 0
        )
        assert timing[key]["peak_vram_bytes"] is None


def test_live_plan_steps():
    scene = {"objects": {"table": {}}, "location": "table"}
    text = '{"plan":[{"step":1,"action":"inspect","target":"table"},'
    assert plan_trace(text, scene, partial=True)[0][1] == "valid"
    assert (
        plan_trace(
            text + '{"step":2,"action":"inspect","target":"absent"}',
            scene,
            partial=True,
        )[1][1]
        == "error"
    )


def test_cli_reports_first_action_before_plan_finishes(capsys):
    from src.inference.chat_cli import print_stream

    scene = {"objects": {"table": {}}, "location": "table"}

    def chunks():
        yield '{"feasible":true,"goal":"look","plan":[{"step":1,"action":"inspect","target":"table"}'
        assert "valid" in capsys.readouterr().err
        yield "]}"

    answer = print_stream(chunks(), scene)
    assert json.loads(answer)["goal"] == "look"
