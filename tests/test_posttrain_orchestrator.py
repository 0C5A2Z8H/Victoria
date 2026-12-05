import json

import pytest
import torch

from scripts import run_posttrain as relay
from src.training.trainer_pretrain import snapshot_steps


def dump(path, obj):
    path.write_text(json.dumps(obj))


def test_terminal_gate_needs_events_and_matching_immutable_snapshots(tmp_path):
    cfg = {"target_tokens": 10001, "global_tokens": 10}
    final = 1001
    for step, names in snapshot_steps(10001, 10).items():
        for name in names:
            torch.save(
                {
                    "steps": step,
                    "tokens_seen": min(step * 10, 10001),
                    "inventory": {"tokenizer": "sig"},
                    "model": {"x": torch.eye(1)},
                },
                tmp_path / f"{name}.pt",
            )
    events = tmp_path / "events"
    terminal = {
        "event": "checkpoint",
        "step": final,
        "tokens_seen": 10001,
        "snapshots": ["final", "soup-05"],
    }
    validation = {
        "event": "validation",
        "step": final,
        "en": {"bpb": 0.5},
        "zh": {"bpb": 0.6},
    }
    events.write_text(json.dumps(validation) + "\n")
    with pytest.raises(ValueError, match="terminal"):
        relay.check_final(tmp_path, events, cfg, "sig")
    events.write_text(
        "\n".join(
            map(
                json.dumps,
                [validation, terminal, {"event": "summary"}, {"finished": True}],
            )
        )
    )
    assert len(relay.check_final(tmp_path, events, cfg, "sig")) == 6
    with pytest.raises(ValueError, match="snapshot"):
        relay.check_final(tmp_path, events, cfg, "wrong")
    (tmp_path / "soup-02.pt").unlink()
    with pytest.raises(FileNotFoundError):
        relay.check_final(tmp_path, events, cfg, "sig")


def test_ood_validation_selection_and_exact_tie(tmp_path):
    reports = {name: tmp_path / name for name in relay.MODELS}
    scores = dict.fromkeys(relay.METRICS, 0.7)
    for path in reports.values():
        dump(path, {"count": 500, "metrics": scores})
    assert relay.winner(reports) == "Embodied-Full"
    path = reports["Embodied-LoRA"]
    scores.update(executable=0.8, json_valid=0.6)
    dump(path, {"count": 500, "metrics": scores})
    assert relay.winner(reports) == "Embodied-LoRA"
    for count, val in [(499, 0.6), (500, float("nan"))]:
        dump(path, {"count": count, "metrics": dict(scores, executable=val)})
        with pytest.raises(ValueError, match="500"):
            relay.winner(reports)


def test_resume_interrupted_training_and_validate_receipts(tmp_path):
    source = tmp_path / "base"
    output = tmp_path / "final.pt"
    source.write_text("base")
    calls = []
    state = tmp_path / "state"
    report = tmp_path / "report.md"

    def runner(cmd, check):
        calls.append(cmd)
        if len(calls) == 1:
            (tmp_path / "latest.pt").write_text("saved")
            raise RuntimeError("interrupted")
        assert cmd[-1] == "--resume" and check
        output.write_text("completed")

    def run():
        pipe = relay.Pipeline(state, report, "cpu", runner)
        pipe.stage(
            "SFT",
            "module",
            [],
            [source],
            [output],
            lambda: {"loss": 1.0},
            training=tmp_path,
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        run()
    assert json.loads(state.read_text())["SFT"]["status"] == "failed"
    run()
    run()
    assert len(calls) == 2
    output.write_text("altered")
    with pytest.raises(ValueError, match="artifacts changed"):
        run()
    source.write_text("different base")
    with pytest.raises(ValueError, match="Inputs changed"):
        run()


def test_relay_order_uses_validation_winner_and_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sig = "local"
    relay.TOKENIZER.parent.mkdir(parents=True)
    relay.TOKENIZER.write_text(sig)
    sig = relay.fingerprint(relay.TOKENIZER)
    monkeypatch.setattr(relay, "wait_pid", lambda pid: None)
    monkeypatch.setattr(relay, "check_final", lambda *args: [])
    for directory in (
        relay.GENERAL,
        relay.EMBODIED,
        relay.DATA / "val_en",
        relay.DATA / "val_zh",
    ):
        directory.mkdir(parents=True)
    for d, key, counts in (
        (relay.GENERAL, "tokenizer", {"train": 200000, "val": 2000}),
        (
            relay.EMBODIED,
            "tokenizer_sha256",
            {"train": 27500, "val": 500, "test_500": 500, "dpo_pool_4k": 4000},
        ),
    ):
        manifest = {key: sig, "splits": {}}
        for split, count in counts.items():
            path = d / f"{split}.jsonl"
            path.write_bytes(b"{}\n" * count)
            manifest["splits"][split] = {
                "count": count,
                "sha256": relay.fingerprint(path),
            }
        if d == relay.EMBODIED:
            manifest["replay_train_sha256"] = relay.fingerprint(
                relay.GENERAL / "train.jsonl"
            )
        dump(d / "manifest.json", manifest)
    for lang in ("en", "zh"):
        dump(relay.DATA / f"val_{lang}/manifest.json", {"shards": []})
    cfg = tmp_path / "configs"
    cfg.mkdir()
    (cfg / "pretrain_main.yaml").write_text("{}")
    for name, batch, accum, epochs, interval in (
        ("sft_general", 8, 8, 2, 1000),
        ("sft_embodied", 8, 4, 2, 400),
        ("dpo_embodied", 2, 8, 1, 100),
    ):
        dump(
            cfg / f"{name}.yaml",
            {
                "batch_size": batch,
                "grad_accum": accum,
                "epochs": epochs,
                "eval_every": interval,
                "lr": 0.00002,
                "lora_lr": 0.0001,
            },
        )
    commands, notes = [], []

    class MockController:
        def record(self, msg):
            notes.append(msg)

        def stage(self, name, module, args, inputs, outputs, verify, training=None):
            commands.append((name, args))
            if "validation" in name:
                assert "--data" in args and relay.EMBODIED / "val.jsonl" in args
                outputs[0].parent.mkdir(parents=True)
                score = 0.75 if "LoRA" in name else 0.7
                dump(
                    outputs[0],
                    {"count": 500, "metrics": dict.fromkeys(relay.METRICS, score)},
                )
                verify()

    relay.run(MockController(), None)
    assert [name for name, _ in commands] == [
        "Soup",
        "Chat-SFT",
        "Embodied-Full",
        "Embodied-LoRA",
        "Embodied-Full validation",
        "Embodied-LoRA validation",
        "Preference pairs",
        "Embodied-DPO",
    ]
    for position, expected in (
        (1, (8, 8, 2, 1000)),
        (2, (8, 4, 2, 400)),
        (3, (8, 4, 2, 400)),
        (7, (2, 8, 1, 100)),
    ):
        args = commands[position][1]
        assert float(args[args.index("--lr") + 1]) == (
            0.0001 if position == 3 else 0.00002
        )
        assert (
            tuple(
                args[args.index(flag) + 1]
                for flag in ("--batch-size", "--grad-accum", "--epochs", "--eval-every")
            )
            == expected
        )
    for _, args in commands[-2:]:
        assert (
            args[args.index("--checkpoint") + 1]
            == relay.POST / "Embodied-LoRA/final.pt"
        )
    assert "人工检视" in notes[-1]

    # First-launch gates inspect all six files, including the held-out test and DPO pool.
    for directory, names in (
        (relay.GENERAL, ("train", "val")),
        (relay.EMBODIED, ("train", "val", "test_500", "dpo_pool_4k")),
    ):
        for name in names:
            split_file = directory / f"{name}.jsonl"
            content = split_file.read_bytes()
            split_file.write_bytes(b"[]" + content[2:])
            with pytest.raises(ValueError, match="checksum"):
                relay.run(MockController(), None)
            split_file.write_bytes(content)
    path = relay.EMBODIED / "manifest.json"
    manifest = relay.read(path)
    manifest["replay_train_sha256"] = "other"
    dump(path, manifest)
    with pytest.raises(ValueError, match="Stage 2 replay"):
        relay.run(MockController(), None)
    pool = relay.EMBODIED / "dpo_pool_4k.jsonl"
    pool.write_bytes(b"{}\n")
    manifest["splits"]["dpo_pool_4k"]["sha256"] = relay.fingerprint(pool)
    dump(path, manifest)
    with pytest.raises(ValueError, match="count mismatch"):
        relay.run(MockController(), None)
    assert len(commands) == 8


def test_wait_pid_fallback_without_pidfd_open(monkeypatch):
    import os
    import subprocess
    import sys

    if hasattr(os, "pidfd_open"):
        monkeypatch.delattr(os, "pidfd_open")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
    try:
        relay.wait_pid(proc.pid, poll_seconds=0.05)
    finally:
        proc.wait()
    assert proc.returncode == 0
