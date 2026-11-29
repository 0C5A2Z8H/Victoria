import json

import numpy as np
import pytest
import torch

from src.model.gpt import GPTConfig, GPTForCausalLM
from src.training.trainer_pretrain import (
    TrainingData,
    load_latest,
    make_optimizer,
    save_latest,
    step_phase,
    train_step,
    wsd_lr,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resume_across_annealing_boundary(tmp_path, device):
    for phase, token in (("A", 3), ("B", 7)):
        folder = tmp_path / phase
        folder.mkdir()
        arr = (np.arange(257) % 3 + token).astype("<u2")
        arr.tofile(folder / "0.bin")
        (folder / "manifest.json").write_text(
            json.dumps(
                {"tokenizer": "test", "shards": [{"tokens": len(arr), "file": "0.bin"}]}
            )
        )
    c = GPTConfig(
        vocab_size=16,
        max_seq_len=4,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
    )
    data = TrainingData(tmp_path, 4, seed=601, signature="test")
    data.check_budget(39, 8)
    model = GPTForCausalLM(c).to(device)
    opt = make_optimizer(model, 0.01)
    cfg = {"target_tokens": 39, "global_tokens": 8}

    def run(step, m, o, d):
        phase = step_phase(step, 5)
        assert phase == ("A" if step < 4 else "B")
        n = min(8, 39 - step * 8)
        return train_step(m, o, d, phase, n, 1, wsd_lr(step, 5, 0.01), device)

    for step in range(4):
        run(step, model, opt, data)
    save_latest(tmp_path / "latest.pt", model, opt, data, 4, cfg)
    assert data.cursors == {"A": 8, "B": 0}
    uninterrupted = run(4, model, opt, data)
    clone = GPTForCausalLM(c).to(device)
    new_opt = make_optimizer(clone, 0.01)
    resumed = TrainingData(tmp_path, 4, seed=601, signature="test")
    assert load_latest(tmp_path / "latest.pt", clone, new_opt, resumed, cfg) == 4
    actual = run(4, clone, new_opt, resumed)
    assert actual["phase"] == "B" and actual["tokens"] == 7
    assert actual["loss"] == uninterrupted["loss"]
    for left, right in zip(model.parameters(), clone.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert resumed.cursors == data.cursors
    assert abs(wsd_lr(99, 100, 0.01) - 1e-5) < 1e-12


def test_calibration_selection():
    from scripts.benchmark_throughput import select_model

    seconds = 94.5 * 3600
    runs = {
        "600m": {"tokens_s": 12000, "micro_batch_size": 8},
        "760m": {"tokens_s": 15e9 / seconds, "micro_batch_size": 7},
    }
    assert select_model(runs)["target_tokens"] == 15_000_000_000
    runs["760m"]["tokens_s"] -= 1
    config = select_model(runs)
    assert config["model"].endswith("600m.yaml")
    assert config["target_tokens"] == int(12000 * seconds)
    assert sum(config["prepare_tokens"].values()) >= config["target_tokens"] * 1.05
    runs["760m"]["tokens_s"] = 100000
    assert select_model(runs)["target_tokens"] == 18_000_000_000


def test_gradient_clip_and_nan_stop():
    class Batch:
        seq = 4

        def batch(self, phase, rows, device):
            ids = torch.ones(rows, self.seq, dtype=torch.long, device=device)
            return ids, ids

    model = GPTForCausalLM(
        GPTConfig(
            vocab_size=16, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32
        )
    )
    opt = make_optimizer(model, 0.01)

    def large_loss(model, x, y):
        return model.embed.weight.sum() * 100.0

    metrics = train_step(model, opt, Batch(), "A", 8, 1, 0.01, "cpu", large_loss)
    assert metrics["grad_norm"] > 1.0
    assert model.embed.weight.grad.norm() <= 1.00001
    before = model.embed.weight.detach().clone()
    with pytest.raises(RuntimeError, match="non-finite"):
        train_step(
            model,
            opt,
            Batch(),
            "A",
            8,
            1,
            0.01,
            "cpu",
            lambda m, x, y: m.embed.weight.sum() * float("nan"),
        )
    assert torch.equal(model.embed.weight, before)
