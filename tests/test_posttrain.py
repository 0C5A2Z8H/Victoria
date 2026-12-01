import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts import average_checkpoints
from src.data import prepare_dpo
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.model.lora import load_adapter
from src.tokenizer.train_tokenizer import train
from src.training import trainer_dpo, trainer_sft
from src.training.posttrain import digest, load_base


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_cpu_posttraining_pipeline(tmp_path, monkeypatch):
    torch.manual_seed(4)
    tok_path = tmp_path / "tok"
    tok = train(["please get the missing apple"], tok_path, 290)
    sig = digest(tok_path / "tokenizer.json")
    cfg = GPTConfig(
        vocab_size=len(tok),
        d_model=16,
        d_ff=24,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        max_seq_len=128,
    )
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    names = [f"soup-{i:02}" for i in range(1, 5)] + ["final"]
    for name in names:
        model = GPTForCausalLM(cfg)
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": asdict(cfg),
                "inventory": {"tokenizer": sig},
            },
            snapshots / f"{name}.pt",
        )
    (snapshots / "soup-05.pt").hardlink_to(snapshots / "final.pt")
    for lang in ("en", "zh"):
        val = tmp_path / f"val_{lang}"
        val.mkdir()
        np.array([2, 3, 4, 5], dtype="<u2").tofile(val / "val.bin")
        (val / "manifest.json").write_text(
            json.dumps(
                {
                    "tokenizer": sig,
                    "shards": [{"tokens": 4, "bytes": 5, "file": "val.bin"}],
                }
            )
        )
    validate = average_checkpoints.validation_metrics

    def checked_validation(*args, batch_size):
        assert batch_size == 2
        return validate(*args, batch_size=batch_size)

    monkeypatch.setattr(average_checkpoints, "validation_metrics", checked_validation)
    report = tmp_path / "soup.json"
    average_checkpoints.main(
        [
            "--batch-size",
            "2",
            "--snapshots",
            str(snapshots),
            "--output-dir",
            str(tmp_path),
            "--report",
            str(report),
            "--tokenizer",
            str(tok_path),
            "--data-root",
            str(tmp_path),
        ]
    )
    records = json.loads(report.read_text())
    assert [Path(p).stem for p in records["inputs"]] == names
    assert records["comparisons"][0]["weights"] == [0.2] * 5
    assert all(len(c["weights"]) == 5 for c in records["comparisons"])
    assert records["winner"]["mean_bpb"] == min(
        r["mean_bpb"] for r in records["comparisons"]
    )
    uniform, _ = load_base(tmp_path / "final_soup_uniform.pt", sig)
    source_weights = [
        load_base(snapshots / f"{name}.pt", sig)[0].embed.weight.detach()
        for name in names
    ]
    torch.testing.assert_close(
        uniform.embed.weight, torch.stack(source_weights).mean(0)
    )
    base = records["selected"]
    sft = tmp_path / "sft"
    sft.mkdir()
    rows = [
        {
            "messages": [
                {"role": "user", "content": f"get apple {i}"},
                {"role": "assistant", "content": "missing"},
            ]
        }
        for i in range(5)
    ]
    jsonl(sft / "train.jsonl", rows[:4])
    jsonl(sft / "val.jsonl", rows[4:])
    options = ["--tokenizer", str(tok_path), "--batch-size", "2", "--epochs", "1"]
    for mode in ("full", "lora"):
        args = [
            "--mode",
            mode,
            "--data-dir",
            str(sft),
            "--checkpoint",
            str(base),
            "--output-dir",
            str(tmp_path / mode),
            *options,
        ]
        trainer_sft.main([*args, "--stop-after", "1"])
        trainer_sft.main([*args, "--resume"])
        base = tmp_path / mode / "final.pt"
        assert base.is_file()
    adapter = load_adapter(
        load_base(tmp_path / "full/final.pt", sig)[0], tmp_path / "lora/adapter.pt"
    ).eval()
    merged = load_base(base, sig)[0].eval()
    ids = torch.tensor([[4, 6, 8]])
    torch.testing.assert_close(
        adapter(ids).logits, merged(ids).logits, rtol=1e-5, atol=1e-6
    )
    pool = tmp_path / "pool.jsonl"
    reference = {"feasible": False, "reason": "missing", "plan": []}
    jsonl(
        pool, [dict(row, reference=reference, goal_state={}, scene={}) for row in rows]
    )

    def sample(model, tokenizer, prompt, cfg, seed):
        assert cfg["top_p"] == 0.95 and cfg["temperature"] == 0.8
        group = ["bad"] * cfg["samples_per_prompt"]
        if sample.calls == 0:
            group[0] = json.dumps(reference)
        sample.calls += len(group)
        return group

    sample.calls = 0
    monkeypatch.setattr(prepare_dpo, "sample_group", sample)
    config = tmp_path / "dpo.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "samples_per_prompt": 4,
                "temperature": 0.8,
                "top_p": 0.95,
                "max_new_tokens": 12,
                "min_pairs": 3,
                "max_pairs": 5,
                "validation_fraction": 0.2,
            }
        )
    )
    pairs = tmp_path / "pairs"
    prepare_dpo.main(
        [
            "--checkpoint",
            str(base),
            "--tokenizer",
            str(tok_path),
            "--pool",
            str(pool),
            "--output-dir",
            str(pairs),
            "--config",
            str(config),
        ]
    )
    assert sample.calls == 20
    assert (
        json.loads((pairs / "manifest.json").read_text())["counts"][
            "reference_fallback"
        ]
        == 4
    )
    out = tmp_path / "dpo"
    dpo_args = [
        "--checkpoint",
        str(base),
        "--data-dir",
        str(pairs),
        "--output-dir",
        str(out),
        *options,
    ]
    trainer_dpo.main([*dpo_args, "--stop-after", "1"])
    cache = (out / "reference.pt").stat()
    trainer_dpo.main([*dpo_args, "--resume"])
    assert cache.st_mtime_ns == (out / "reference.pt").stat().st_mtime_ns
    metrics = [
        json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["step"] for r in metrics] == [1, 2]
    assert 0 <= metrics[-1]["val_accuracy"] <= 1 and np.isfinite(
        metrics[-1]["val_reward_margin"]
    )
    assert (out / "final.pt").is_file()
    continuous = tmp_path / "continuous"
    dpo_args[dpo_args.index(str(out))] = str(continuous)
    trainer_dpo.main(dpo_args)
    final = load_base(continuous / "final.pt", sig)[0]
    for a, b in zip(
        final.parameters(),
        load_base(out / "final.pt", sig)[0].parameters(),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    with pytest.raises(ValueError, match="signature"):
        load_base(base, "wrong")


def test_batch_sampling_reuses_prefill_and_stops_each_completion(tmp_path, monkeypatch):
    tok = train(["prompt abc {}"], tmp_path / "tok", 290)
    cfg = GPTConfig(
        vocab_size=len(tok),
        d_model=16,
        d_ff=24,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        max_seq_len=32,
    )
    model = GPTForCausalLM(cfg).eval()
    prompt = "prompt"
    ids = tok.encode(prompt, add_special_tokens=False)
    end, eos = [tok.convert_tokens_to_ids(s) for s in ("<|im_end|>", "<|endoftext|>")]
    a, b = [tok.encode(t, add_special_tokens=False)[0] for t in ("a", "b")]
    draws = [[end, a, b, a], [a, eos, b, b], [a, a, end, eos]]
    histories = [list(ids) for _ in range(4)]
    calls = []
    hidden = model.hidden_states

    def observed(x, **kwargs):
        calls.append(x.shape)
        return hidden(x, **kwargs)

    monkeypatch.setattr(model, "hidden_states", observed)

    def check_logits(logits, temperature, top_p, generator):
        for row, history in zip(logits, histories, strict=True):
            expected, _ = hidden(torch.tensor([history]))
            torch.testing.assert_close(
                row, model.head(expected[0, -1]), atol=2e-6, rtol=1e-5
            )
        step = draws.pop(0)
        for history, token in zip(histories, step, strict=True):
            history.append(token)
        return torch.tensor(step)

    monkeypatch.setattr(prepare_dpo, "draw", check_logits)
    cfg = {
        "samples_per_prompt": 4,
        "max_new_tokens": 8,
        "temperature": 0.8,
        "top_p": 0.95,
    }
    assert prepare_dpo.sample_group(model, tok, prompt, cfg, 42) == [
        "",
        "a",
        "bb",
        "ab",
    ]
    assert calls == [(1, len(ids)), (4, 1), (4, 1)]


def test_preference_collection_resumes_each_prompt(tmp_path):
    ref = {"feasible": False, "reason": "missing", "plan": []}
    rows = [
        {
            "messages": [{"role": "user", "content": str(i)}],
            "scene": {},
            "goal_state": {},
            "reference": ref,
        }
        for i in range(4)
    ]
    pool = tmp_path / "pool"
    jsonl(pool, rows)
    out = tmp_path / "pairs"
    cfg = {
        "samples_per_prompt": 4,
        "min_pairs": 2,
        "max_pairs": 4,
        "validation_fraction": 0.3,
    }
    calls = []
    interrupted = True

    def sample(row, seed):
        i = int(row["messages"][0]["content"])
        calls.append((i, seed))
        if i == 2 and interrupted:
            raise RuntimeError("power loss")
        if i == 0:
            return [""] * 4
        return [json.dumps(ref), " ", f"bad {seed}", "too_long"]

    def fits(prompt, text):
        return text != "too_long"

    def run(dest, provenance):
        return prepare_dpo.collect(pool, dest, sample, cfg, 42, provenance, fits)

    with pytest.raises(RuntimeError, match="power loss"):
        run(out, {"weights": "a"})
    with pytest.raises(ValueError, match="different inputs"):
        run(out, {"weights": "b"})
    interrupted = False
    manifest = run(out, {"weights": "a"})
    assert [i for i, _ in calls] == [0, 1, 2, 2, 3]
    assert calls[2] == calls[3]
    assert manifest["counts"] == {
        "prompts_sampled": 4,
        "empty_or_overlength": 1,
        "on_policy": 3,
    }
    assert run(tmp_path / "fresh", {"weights": "a"}) == manifest
    for path in out.glob("*.jsonl"):
        for line in path.read_text().splitlines():
            assert json.loads(line)["rejected"].startswith("bad ")


def test_soup_alias_accepts_equivalent_copy_and_rejects_different_snapshot(tmp_path):
    paths = [tmp_path / f"soup-{i:02}.pt" for i in range(1, 6)]
    final = tmp_path / "final.pt"
    for step, path in enumerate(paths, 1):
        torch.save({"model": {"x": torch.tensor([float(step)])}, "steps": step}, path)
    state = torch.load(paths[-1], weights_only=True)
    torch.save(state, final)
    assert average_checkpoints.soup_inputs(tmp_path) == [*paths[:4], final]
    paths[0].unlink()
    paths[0].hardlink_to(paths[1])
    with pytest.raises(ValueError, match="distinct"):
        average_checkpoints.soup_inputs(tmp_path)
    state["model"]["x"] += 1
    torch.save(state, final)
    with pytest.raises(ValueError, match="soup-05"):
        average_checkpoints.soup_inputs(tmp_path)


def test_validation_batch_size_by_context_and_device():
    from src.eval.validation import validation_batch_size

    assert validation_batch_size("cpu", 2048) == 1
    assert validation_batch_size("cuda", 2048) == 8
    assert validation_batch_size("cuda:0", 4096) == 4
    assert validation_batch_size("cpu", 2048, 3) == 3
    with pytest.raises(ValueError):
        validation_batch_size("cpu", 2048, 0)
