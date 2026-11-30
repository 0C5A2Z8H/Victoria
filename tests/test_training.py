import json
import os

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

# Keep the hardware checks active unless the caller explicitly hides all GPUs.
CUDA_HIDDEN = pytest.mark.skipif(
    os.environ.get("CUDA_VISIBLE_DEVICES") == "",
    reason="CUDA explicitly disabled for CPU-only run",
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA_HIDDEN)])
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


def test_probe_budget_and_divisors():
    from scripts.benchmark_throughput import choose_micro_batch, projection
    from scripts.compare_precision import compare_traces
    from src.training.trainer_pretrain import validate_micro_batch

    def eager_peak(rows):
        return None if rows >= 64 else 8 + 2.3 * rows

    micro, trials = choose_micro_batch(eager_peak, 256)
    assert micro == 16 and all(256 % t["micro_batch"] == 0 for t in trials)
    validate_micro_batch(524288, 2048, micro)
    with pytest.raises(ValueError):
        validate_micro_batch(524288, 2048, 22)
    p = projection(
        20000, {"non_embedding": 500_000_000, "training_flops_per_token": 4e9}, 148
    )
    assert p["projected_tokens"] == 10_044_000_000
    assert p["tokens_per_non_embedding_parameter"] == pytest.approx(20.088)
    traces = [{"loss": 2.0, "grad_norm": 1.0}] * 200
    assert compare_traces(traces, traces)["passed"]
    spike = {"loss": 2.06, "grad_norm": 2.0}
    result = compare_traces(traces, traces[:-1] + [spike])
    assert result["passed"] and result["abs_delta_of_last20_means"] == pytest.approx(
        0.003
    )
    assert not compare_traces(traces, traces[:-20] + [spike] * 20)["passed"]
    assert not compare_traces(traces, [{"loss": 2, "grad_norm": 2.01}] + traces[1:])[
        "passed"
    ]
    assert not compare_traces(
        traces, [{"loss": float("nan"), "grad_norm": 1}] + traces[1:]
    )["passed"]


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


@pytest.mark.parametrize(
    ("device", "amp"),
    [
        ("cpu", False),
        pytest.param("cuda", False, marks=CUDA_HIDDEN),
        pytest.param("cuda", True, marks=CUDA_HIDDEN),
    ],
)
def test_chunked_ce_matches_full_loss_and_all_gradients(device, amp):
    from copy import deepcopy

    from torch.nn import functional as F

    from src.training.trainer_pretrain import loss_sum

    torch.manual_seed(17)
    model = GPTForCausalLM(
        GPTConfig(
            vocab_size=512,
            max_seq_len=32,
            d_model=32,
            n_layers=1,
            n_heads=4,
            n_kv_heads=2,
            d_ff=64,
        )
    ).to(device)
    reference = deepcopy(model)
    ids = torch.randint(0, 512, (3, 29), device=device)
    labels = ids.roll(-1, 1)
    labels[:, ::7] = -100
    with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
        actual = loss_sum(model, ids, labels)
        expected = F.cross_entropy(
            reference(ids).logits.flatten(0, 1).float(),
            labels.flatten(),
            reduction="sum",
        )
    # In FP32 compare raw sum gradients; in AMP use the real optimizer-step
    # normalization and additionally check norm-relative error across all weights.
    scale = 524288 if amp else 1
    (actual / scale).backward()
    (expected / scale).backward()
    assert (actual - expected).abs().item() < 1e-4
    errors = [
        (a.grad - b.grad).abs().max().item()
        for a, b in zip(model.parameters(), reference.parameters(), strict=True)
    ]
    assert max(errors) < 1e-4
    if amp:
        grads = torch.cat([p.grad.flatten() for p in model.parameters()])
        refs = torch.cat([p.grad.flatten() for p in reference.parameters()])
        assert (grads - refs).norm() / refs.norm() < 0.01


def test_fixed_shape_partial_step_compiles_once(monkeypatch):
    from copy import deepcopy

    from torch._dynamo.testing import CompileCounter

    from src.training.trainer_pretrain import compiled_loss

    torch.manual_seed(42)
    model = GPTForCausalLM(
        GPTConfig(
            vocab_size=32, d_model=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=32
        )
    )
    ref = deepcopy(model)
    ids = torch.arange(16).reshape(4, 4)

    class Rows:
        seq = 4
        cursor = 0

        def batch(self, phase, rows, device):
            start = self.cursor
            self.cursor += rows
            return ids[start : self.cursor].clone(), (
                ids[start : self.cursor] + 1
            ).clone()

    count = CompileCounter()
    compile_fn = torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda fn, **opts: compile_fn(fn, backend=count, **opts)
    )
    fast = compiled_loss(model)
    opt = make_optimizer(model, 0.01)
    ref_opt = make_optimizer(ref, 0.01)
    data = Rows()
    other = Rows()
    for budget in [8, 3]:
        result = train_step(model, opt, data, "A", budget, 2, 0.01, "cpu", fast)
        expected = train_step(ref, ref_opt, other, "A", budget, 1, 0.01, "cpu")
        assert result["loss"] == pytest.approx(expected["loss"], abs=1e-5)
    assert count.frame_count == 1 and data.cursor == other.cursor == 3
    for left, right in zip(model.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(left, right, rtol=2e-4, atol=3e-6)
