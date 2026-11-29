import json
import math
from collections import deque

import numpy as np
import pytest
import torch

from src.eval.validation import validation_metrics
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.training.trainer_pretrain import (
    prepare_log,
    rolling_rate,
    save_snapshots,
    snapshot_steps,
)


def test_token_weighted_validation_with_padding_and_multiple_shards():
    torch.manual_seed(4)
    model = GPTForCausalLM(
        GPTConfig(
            vocab_size=16,
            max_seq_len=4,
            d_model=16,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
        )
    )
    parts = [np.array([2, 0, 4, 5, 8, 1, 0]), np.array([6, 7, 0])]
    expected = 0.0
    for tokens in parts:
        for i in range(0, len(tokens), 4):
            targets = torch.tensor(tokens[i : i + 4])
            x = torch.cat((torch.tensor([tokens[i - 1] if i else 0]), targets[:-1]))
            logp = model(x[None]).logits[0].log_softmax(-1)
            expected -= sum(logp[j, t].item() for j, t in enumerate(targets) if t)
    result = validation_metrics(model, parts, 23, "cpu", batch_size=2)
    assert result["tokens"] == 7 and result["bytes"] == 23
    assert result["loss"] == pytest.approx(expected / 7)
    assert result["bpb"] == pytest.approx(expected / (23 * math.log(2)))
    assert model.training


def test_immutable_snapshots_and_resume_tail(tmp_path):
    schedule = snapshot_steps(10_113_864_045, 524288)
    end = math.ceil(10_113_864_045 / 524288)
    assert "final" in schedule[end] and "soup-05" in schedule[end]
    for i, name in enumerate(("2.5B", "5B", "7.5B"), 1):
        assert name in schedule[math.ceil(i * 2.5e9 / 524288)]
    soup = [
        s
        for s, names in sorted(schedule.items())
        if any(n.startswith("soup-") for n in names)
    ]
    assert len(soup) == 5 and min(soup) > end * 0.95
    assert max(np.diff(soup)) - min(np.diff(soup)) <= 1

    model = GPTForCausalLM(
        GPTConfig(
            vocab_size=16, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32
        )
    )
    names = ["final", "soup-05"]
    save_snapshots(tmp_path, names, model, {"tokenizer": "test"}, 10, 100)
    (tmp_path / "soup-05.pt").unlink()
    save_snapshots(tmp_path, names, model, {"tokenizer": "test"}, 10, 100)
    final = tmp_path / "final.pt"
    assert final.stat().st_ino == (tmp_path / "soup-05.pt").stat().st_ino
    assert final.stat().st_mode & 0o222 == 0
    state = torch.load(final, weights_only=True)
    assert state["steps"] == 10 and state["tokens_seen"] == 100
    assert "optimizer" not in state

    path = tmp_path / "train.jsonl"
    path.write_text('{"event":"train","step":2}\n{"event":"train","step":3}\n{"step":')
    prepare_log(path, 2)
    assert [json.loads(l)["step"] for l in path.read_text().splitlines()] == [2]


def test_rolling_throughput_excludes_partial_or_compile_steps():
    window = deque(maxlen=5)
    for _ in range(4):
        assert rolling_rate(window, 100, 0.01, steady=True) is None
    assert rolling_rate(window, 100, 10, steady=False) is None
    for _ in range(4):
        assert rolling_rate(window, 100, 0.004, steady=True) is None
    assert rolling_rate(window, 100, 0.014, steady=True) == pytest.approx(500 / 0.030)
