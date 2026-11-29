import json
import os

import pytest

from scripts import run_overnight as night


def event(step):
    return {
        "event": "train",
        "step": step,
        "tokens": 524288,
        "tokens_seen": step * 524288,
        "seconds": 27,
        "tokens_s": 19000,
        "rolling_tokens_s": 18000 if step >= 6 else None,
        "loss": 11 - step * 0.01,
        "grad_norm": 1.4,
        "graphs": 1,
        "peak_GB": 61,
        "peak_reserved_GB": 70,
    }


def test_status_checks_freshness_and_lost_jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    night.LOGS.mkdir(parents=True)
    path = night.LOGS / "ablation.exit"
    path.write_text("0")
    os.utime(path, (10, 10))
    monkeypatch.setattr(night, "session_exists", lambda _: False)
    with pytest.raises(RuntimeError, match="ablation"):
        night.finished("ablation", "hw3-ablation", since=20)
    assert night.finished("ablation", "hw3-ablation", since=5)
    path.write_text("3")
    with pytest.raises(RuntimeError, match="3"):
        night.finished("ablation", "hw3-ablation", since=5)


def test_first_twenty_gate(tmp_path):
    path = tmp_path / "events.jsonl"
    records = [event(i) for i in range(1, 21)]
    path.write_text("".join(json.dumps(x) + "\n" for x in records) + '{"unfinished"')
    result = night.inspect_steps(path)
    assert result["steps"] == 20 and result["steady"] == pytest.approx(524288 / 27)
    assert result["last_loss"] < result["first_loss"]
    for key, value in (
        ("rolling_tokens_s", 15999),
        ("grad_norm", float("inf")),
        ("loss", float("nan")),
    ):
        broken = records[:5] + [{**records[5], key: value}]
        path.write_text("".join(json.dumps(x) + "\n" for x in broken))
        with pytest.raises(RuntimeError):
            night.inspect_steps(path)


def test_lost_main_and_breaker(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(event(1))
        + "\n"
        + json.dumps({"event": "breaker", "reason": "bad grad"})
        + "\n"
    )
    with pytest.raises(RuntimeError, match="bad grad"):
        night.inspect_steps(path)
    path.write_text(json.dumps(event(2)) + "\n")
    with pytest.raises(RuntimeError, match="step|步骤"):
        night.inspect_steps(path)


def test_launch_refuses_existing_session_and_reattaches_only_same_id(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    night.LOGS.mkdir(parents=True)
    monkeypatch.setattr(night, "session_exists", lambda _: True)
    with pytest.raises(RuntimeError, match="已存在"):
        night.launch(123)
    night.LAUNCH.write_text(json.dumps({"since": 123, "id": "$3"}))
    monkeypatch.setattr(night, "owned_session", lambda identity: identity == "$3")
    assert night.launch(123) == "$3"
    monkeypatch.setattr(night, "owned_session", lambda _: False)
    with pytest.raises(RuntimeError, match="记录"):
        night.launch(123)


def test_failure_report_without_starting_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    night.LOGS.mkdir(parents=True)
    monkeypatch.setattr(night, "session_exists", lambda _: False)
    monkeypatch.setattr(
        night, "launch", lambda _: pytest.fail("unexpected main launch")
    )
    assert night.supervise(100) == 1
    assert "ablation" in night.REPORT.read_text()


def test_nonfinite_lr_also_trips_gate(tmp_path):
    sample = event(1)
    sample["lr"] = float("nan")
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(sample) + "\n")
    with pytest.raises(RuntimeError, match="lr"):
        night.inspect_steps(path)


@pytest.mark.parametrize("bad", [False, True])
def test_controller_launch_and_stop_without_gpu(tmp_path, monkeypatch, bad):
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    night.LOGS.mkdir(parents=True)
    for job in night.PRODUCERS:
        (night.LOGS / f"{job}.exit").write_text("0")
    (night.REPORT.parent / "optimized_probe.json").write_text(
        json.dumps({"candidates": {"600m_fp8": {"tokens_s": 20139, "peak_GB": 44.42}}})
    )
    monkeypatch.setattr(night, "artifact_summary", lambda _: ["消融验收"])
    monkeypatch.setattr(night, "shard_summary", lambda: "分片验收")
    calls = []

    def tmux(args, **_kwargs):
        calls.append(args)
        operation = args[1]
        code, output = 0, ""
        if operation == "has-session":
            code = 1
        elif operation == "display-message":
            assert f"={night.MAIN}:" in args
            output = "$42\n"
        elif operation == "new-session":
            output = "$42\n"
            rows = [event(i) for i in range(1, 21)]
            if bad:
                rows[7]["grad_norm"] = float("inf")
            night.EVENTS.write_text("".join(json.dumps(e) + "\n" for e in rows))
            assert "conda activate llm-scratch" in args[-1]
            assert "127.0.0.1:7897" in args[-1] and str(night.TRAIN_LOG) in args[-1]
        return SimpleNamespace(stdout=output, returncode=code, stderr="")

    monkeypatch.setattr(night.subprocess, "run", tmux)
    assert night.supervise(1) == int(bad)
    operations = [arg[1] for arg in calls]
    assert operations.count("new-session") == 1
    assert ("kill-session" in operations) == bad
    text = night.REPORT.read_text()
    assert ("grad_norm" in text) if bad else ("主训练继续运行" in text)


def test_steady_aggregate_excludes_recompile(tmp_path):
    rows = [event(i) for i in range(1, 21)]
    for row in rows[1:]:
        row["graphs"] = 2
    rows[1]["seconds"] = 700
    path = tmp_path / "compile.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert night.inspect_steps(path)["steady"] == pytest.approx(524288 / 27)
