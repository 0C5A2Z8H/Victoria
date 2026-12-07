import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict

import torch

from scripts.export_hf_release import export_release
from src.model.gpt import GPTConfig, GPTForCausalLM
from src.tokenizer.train_tokenizer import train


def test_export_can_be_loaded_without_the_repository(tmp_path):
    tok_dir = tmp_path / "tokenizer"
    tok = train(["Hello world 中文"], tok_dir, 300)
    cfg = GPTConfig(
        vocab_size=len(tok),
        max_seq_len=12,
        d_model=16,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=32,
    )
    native = GPTForCausalLM(cfg).eval()
    path = tmp_path / "model.pt"
    torch.save(
        {
            "model": native.state_dict(),
            "model_config": asdict(cfg),
            "inventory": {
                "tokenizer": hashlib.sha256(
                    (tok_dir / "tokenizer.json").read_bytes()
                ).hexdigest()
            },
        },
        path,
    )
    dest = tmp_path / "release"
    export_release(path, dest, tok_dir)
    expected = native(torch.tensor([[4, 5, 6]])).logits.detach()
    code = """import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained('release', trust_remote_code=True).eval()
assert model.__class__.__module__.startswith('transformers_modules')
assert len(AutoTokenizer.from_pretrained('release')) == model.config.vocab_size
torch.save(model(torch.tensor([[4, 5, 6]])).logits.detach(), 'restored.pt')
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code],
        check=True,
        cwd=tmp_path,
        env=dict(
            os.environ, HF_MODULES_CACHE=str(tmp_path / "modules"), HF_HUB_OFFLINE="1"
        ),
    )
    torch.testing.assert_close(
        torch.load(tmp_path / "restored.pt", weights_only=True), expected
    )


def test_report_preserves_measurements_and_missing_cells(tmp_path):
    from scripts.generate_final_report import generate_report

    cell_dir = tmp_path / "outputs/benchmarks/Final"
    cell_dir.mkdir(parents=True)
    (cell_dir / "piqa.json").write_text(
        json.dumps({"model": "Final", "task": "piqa", "value": 0.64})
    )
    generate_report(tmp_path)
    summary = json.loads((tmp_path / "outputs/benchmark_summary.json").read_text())
    assert summary["benchmarks"]["Final"]["piqa"] == 0.64
    assert summary["benchmarks"]["Final"]["mmlu"] is None
    assert "0.64" in (tmp_path / "outputs/FINAL_METRICS_REPORT.md").read_text()


def test_plots_measured_and_pending_panels(tmp_path):
    from scripts.plot_curves import plot_all

    dest = tmp_path / "outputs/benchmarks/Final-Soup"
    dest.mkdir(parents=True)
    (dest / "en_bpb.json").write_text(
        json.dumps({"model": "Final-Soup", "task": "en_bpb", "value": 1.2})
    )
    (dest / "embodied.json").write_text(
        json.dumps(
            {
                "metrics": {"json_valid": 0.9},
                "error_counts": {"json_syntax": 2},
                "count": 20,
            }
        )
    )
    plot_all(tmp_path)
    figures = tmp_path / "report/figures"
    for name in (
        "pretrain_loss_and_bpb",
        "benchmark_trajectory",
        "posttrain_comparison",
        "embodied_error_analysis",
    ):
        assert (figures / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_report_uses_tensorboard_wall_clock_for_elapsed_time(tmp_path):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.summary.writer.record_writer import RecordWriter

    from scripts.generate_final_report import elapsed_hours

    with (tmp_path / "events.out.tfevents.test").open("wb") as stream:
        writer = RecordWriter(stream)
        for when in (100, 3700):
            writer.write(Event(wall_time=when, step=1).SerializeToString())
    assert elapsed_hours(tmp_path) == 1.0


def test_report_uses_last_non_null_rolling_tokens_s(tmp_path):
    from scripts.generate_final_report import generate_report

    log_dir = tmp_path / "outputs/logs"
    log_dir.mkdir(parents=True)
    (log_dir / "pretrain_main.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "event": "train",
                        "tokens_seen": 1000,
                        "phase": "B",
                        "rolling_tokens_s": 20311.0,
                        "seconds": 1.0,
                    }
                ),
                json.dumps(
                    {
                        "event": "train",
                        "tokens_seen": 1100,
                        "phase": "B",
                        "rolling_tokens_s": None,
                        "seconds": 0.5,
                    }
                ),
            ]
        )
        + "\n"
    )
    summary = generate_report(tmp_path)
    assert summary["specifications"]["rolling_tokens_s"] == 20311.0
