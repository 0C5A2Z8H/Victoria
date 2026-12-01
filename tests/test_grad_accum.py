import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from src.model.gpt import GPTConfig, GPTForCausalLM
from src.tokenizer.train_tokenizer import train
from src.training import posttrain, trainer_dpo, trainer_sft


def tiny(vocab=64):
    return GPTForCausalLM(
        GPTConfig(
            vocab_size=vocab,
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            n_layers=1,
            max_seq_len=64,
            d_ff=24,
        )
    )


@pytest.mark.parametrize("dpo", [False, True])
@pytest.mark.parametrize(
    "accumulate", [False, True], ids=["same_batch", "microbatches"]
)
def test_right_padded_objectives_match_masked_batch(
    tmp_path, dpo, accumulate, monkeypatch
):
    torch.manual_seed(42)
    model = tiny()
    inputs = [[8, 7, 9, 3], [3, 4, 12, 11, 1, 2, 3], [4, 6, 9, 12, 5]]
    examples = [(x, [-100, -100, *x[2:]]) for x in inputs]
    if dpo:
        examples = [(ex, ([*ex[0], 3], [*ex[1], 3])) for ex in examples]
    args = SimpleNamespace(
        device="cpu", batch_size=2, output_dir=tmp_path, nll_weight=0.1, beta=0.1
    )
    tok = SimpleNamespace(pad_token_id=1)
    trainer = trainer_dpo if dpo else trainer_sft
    loss, _ = trainer.objective(
        args,
        model,
        tok,
        {"train": examples, "val": examples},
        dict.fromkeys(("checkpoint", "tokenizer", "train", "val"), "sig"),
    )
    native = model.hidden_states

    def masked(ids, **kwargs):
        # One input row per example. An interior token has the padding token ID.
        lens = [len(x) for x in inputs]
        if dpo:
            lens += [len(x) + 1 for x in inputs]
        mask = torch.arange(ids.size(1)) < torch.tensor(lens)[:, None]
        return native(ids, attention_mask=mask)

    monkeypatch.setattr(model, "hidden_states", masked)
    expected_loss = loss("train", [0, 1, 2])[0]
    expected_loss.backward()
    expected_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)

    def unmasked(ids, **kwargs):
        assert kwargs.get("attention_mask") is None
        return native(ids, **kwargs)

    monkeypatch.setattr(model, "hidden_states", unmasked)
    if not accumulate:
        actual_loss = loss("train", [0, 1, 2])[0]
        actual_loss.backward()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        for p, expected in zip(model.parameters(), expected_grads, strict=True):
            torch.testing.assert_close(p.grad, expected, rtol=0, atol=0)
        return

    actual = posttrain.accumulate(model, loss, [[0, 1], [2]], "cpu")
    assert actual == pytest.approx(expected_loss.item(), abs=1e-6)
    for p, expected in zip(model.parameters(), expected_grads, strict=True):
        torch.testing.assert_close(p.grad, expected, rtol=2e-5, atol=1e-6)


def test_partial_accumulation_resume_and_legacy_identity(tmp_path):
    tokpath = tmp_path / "tok"
    tok = train(["hello respond to these questions"], tokpath, 300)
    model = tiny(len(tok))
    base = tmp_path / "base.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": asdict(model.config),
            "inventory": {"tokenizer": posttrain.digest(tokpath / "tokenizer.json")},
        },
        base,
    )
    rows = [
        {
            "messages": [
                {"role": "user", "content": str(i)},
                {"role": "assistant", "content": "hi " * i},
            ]
        }
        for i in range(1, 6)
    ]
    for split in ("train", "val"):
        (tmp_path / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    args = [
        "--checkpoint",
        str(base),
        "--data-dir",
        str(tmp_path),
        "--tokenizer",
        str(tokpath),
        "--mode",
        "lora",
        "--batch-size",
        "1",
        "--epochs",
        "2",
        "--eval-every",
        "2",
    ]

    def invoke(out, *extra):
        trainer_sft.main([*args, "--output-dir", str(tmp_path / out), *extra])

    invoke("continuous", "--grad-accum", "3")
    invoke("resumed", "--grad-accum", "3", "--stop-after", "3")
    with pytest.raises(ValueError, match="resume"):
        invoke("resumed", "--grad-accum", "2", "--resume")
    invoke("resumed", "--grad-accum", "3", "--resume")

    def state(out, file):
        return torch.load(tmp_path / out / file, weights_only=True)

    reference = state("continuous", "latest.pt")
    resumed = state("resumed", "latest.pt")
    assert reference["steps"] == resumed["steps"] == 4
    for name, tensor in reference["model"].items():
        torch.testing.assert_close(tensor, resumed["model"][name], rtol=0, atol=0)
    invoke("legacy", "--stop-after", "1")
    legacy = state("legacy", "latest.pt")
    assert legacy["identity"].pop("grad_accum") == 1
    torch.save(legacy, tmp_path / "legacy/latest.pt")
    invoke("legacy", "--resume")
