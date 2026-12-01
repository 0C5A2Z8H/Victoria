import json

import pytest

from scripts import run_posttrain as relay
from src.data.prepare_dpo import collect


@pytest.mark.parametrize(
    "total,valid", [(499, False), (500, True), (4000, True), (4001, False)]
)
def test_pair_gate(tmp_path, monkeypatch, total, valid):
    monkeypatch.setattr(relay, "PAIRS", tmp_path)
    splits = {}
    for split, count in (("train", total - 1), ("val", 1)):
        path = tmp_path / f"{split}.jsonl"
        path.write_text("{}\n" * count)
        splits[split] = {"count": count, "sha256": relay.fingerprint(path)}
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": splits}))
    if valid:
        assert relay.verify_pairs()["pairs"] == total
    else:
        with pytest.raises(ValueError):
            relay.verify_pairs()


@pytest.mark.parametrize("threshold", [1, 4])
def test_recover_on_policy_and_resume(tmp_path, threshold):
    ref = {"feasible": False, "reason": "absent", "plan": []}
    good = json.dumps(dict(ref, reason="generated refusal"))
    pool = tmp_path / "pool"
    rows = [
        {
            "messages": [{"role": "user", "content": str(i)}],
            "scene": {},
            "goal_state": {},
            "reference": ref,
        }
        for i in range(5)
    ]
    pool.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = {
        "samples_per_prompt": 2,
        "min_pairs": 2,
        "max_pairs": 3,
        "validation_fraction": 0.3,
        "recovery_threshold": threshold,
    }
    calls = {}

    def first(row, seed):
        ident = row["messages"][0]["content"]
        calls[ident] = seed
        return [good, "bad" if ident in ("0", "1") else good]

    retried = []
    interrupted = True

    def second(row, seed):
        ident = row["messages"][0]["content"]
        assert seed != calls[ident]
        retried.append((ident, seed))
        if ident == "3" and interrupted:
            raise RuntimeError("power loss")
        return [good, good] if ident == "2" else ["failure", "failure"]

    def run():
        return collect(
            pool,
            tmp_path / "out",
            first,
            cfg,
            42,
            {},
            lambda p, t: True,
            resample=second,
        )

    if threshold > 2:
        with pytest.raises(RuntimeError, match="power loss"):
            run()
        interrupted = False
    manifest = run()
    assert len(calls) == 5
    if threshold == 1:
        assert not retried
        assert manifest["recovery"]["pairs_added"] == 0
        return
    assert [x for x, _ in retried] == ["2", "3", "3"]
    assert retried[-1] == retried[-2]
    assert manifest["recovery"]["pairs_added"] == 1
    pairs = [
        json.loads(line)
        for file in (tmp_path / "out").glob("*.jsonl")
        for line in file.read_text().splitlines()
    ]
    assert len({p["prompt"][-1]["content"] for p in pairs}) == 3
    added = next(p for p in pairs if p["rejected"] == "failure")
    assert added["chosen"] == good and added["source"] == "on_policy"
    assert run() == manifest
    assert len(retried) == 3


def test_cli_samples_retry_at_higher_temperature(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import yaml

    from src.data import prepare_dpo
    from src.inference import checkpoint

    checkpoint_file = tmp_path / "model.pt"
    checkpoint_file.write_bytes(b"test")
    (tmp_path / "tokenizer.json").write_text("{}")
    model = SimpleNamespace(config=SimpleNamespace(max_seq_len=1024))
    tok = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1, 2])
    monkeypatch.setattr(checkpoint, "load_model", lambda *args: model)
    monkeypatch.setattr(checkpoint, "load_tokenizer", lambda *args: tok)
    cfg = {
        "samples_per_prompt": 4,
        "temperature": 0.8,
        "top_p": 0.95,
        "min_pairs": 2,
        "max_pairs": 3,
        "validation_fraction": 0.1,
    }
    (tmp_path / "config").write_text(yaml.safe_dump(cfg))
    pool = tmp_path / "pool"
    ref = {"feasible": False, "reason": "absent", "plan": []}
    rows = [
        {
            "messages": [{"role": "user", "content": str(i)}],
            "scene": {},
            "reference": ref,
            "goal_state": {},
        }
        for i in range(2)
    ]
    pool.write_text("".join(json.dumps(r) + "\n" for r in rows))
    temperatures = []

    def sample(model, tok, prompt, cfg, seed):
        temperatures.append(cfg["temperature"])
        return [json.dumps(ref) if cfg["temperature"] == 0.8 else "wrong"] * 4

    monkeypatch.setattr(prepare_dpo, "sample_group", sample)
    prepare_dpo.main(
        [
            "--config",
            str(tmp_path / "config"),
            "--checkpoint",
            str(checkpoint_file),
            "--pool",
            str(pool),
            "--output-dir",
            str(tmp_path / "out"),
            "--tokenizer",
            str(tmp_path),
        ]
    )
    assert temperatures == [0.8, 0.8, 1.0, 1.0]
