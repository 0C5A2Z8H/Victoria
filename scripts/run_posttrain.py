"""Wait for the completed pretraining run, execute posttraining, then stop for review."""

import argparse
import fcntl
import functools
import hashlib
import json
import math
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

from scripts.run_overnight import atomic_text
from src.training.trainer_pretrain import snapshot_steps

OUT = Path("outputs")
LOGS = OUT / "logs"
POST = Path("checkpoints/posttrain")
SOUP = Path("checkpoints/soup")
SNAPSHOTS = Path("checkpoints/pretrain/snapshots")
DATA = Path("data/processed")
TOKENIZER = Path("checkpoints/tokenizer/tokenizer.json")
GENERAL = DATA / "sft_general"
EMBODIED = DATA / "sft_embodied"
PAIRS = DATA / "dpo_embodied"
MODELS = ("Embodied-Full", "Embodied-LoRA")
METRICS = ("executable", "refusal_correct", "step_f1", "json_valid")


def read(path):
    return json.loads(path.read_text())


@functools.lru_cache(maxsize=256)
def file_digest(path, dev, ino, size, changed):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(path):
    st = path.stat()
    if not st.st_size:
        raise ValueError(f"Empty artifact {path}")
    return file_digest(path, st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            body = stat.read_text()
            if body[body.rfind(")") + 2 : body.rfind(")") + 3] == "Z":
                return False
        except OSError:
            return False
    return True


def wait_pid(pid, poll_seconds=5.0):
    if pid is None:
        return
    if pid < 1:
        raise ValueError("Expected a positive pretraining PID")
    if hasattr(os, "pidfd_open"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        try:
            polls = select.poll()
            polls.register(fd, select.POLLIN)
            polls.poll()
        finally:
            os.close(fd)
        return
    while pid_alive(pid):
        time.sleep(poll_seconds)


def check_final(snapshots, events, cfg, signature):
    target, batch = cfg["target_tokens"], cfg["global_tokens"]
    schedule = snapshot_steps(target, batch)
    end = math.ceil(target / batch)
    logs = [json.loads(line) for line in events.read_text().splitlines() if line]
    if not logs:
        raise ValueError("Missing pretraining events")
    terminal = next(
        (
            event
            for event in reversed(logs)
            if event.get("event") == "checkpoint" and event.get("step") == end
        ),
        {},
    )

    if terminal.get("tokens_seen") != target or "final" not in terminal.get(
        "snapshots", []
    ):
        raise ValueError("Missing terminal pretraining checkpoint event")
    validation = next(
        (
            r
            for r in reversed(logs)
            if r.get("event") == "validation" and r.get("step") == end
        ),
        {},
    )
    if not all(
        math.isfinite(validation.get(lang, {}).get("bpb", math.nan))
        for lang in ("en", "zh")
    ):
        raise ValueError("Missing finite final bilingual validation")
    paths = []
    for step, names in schedule.items():
        for name in names:
            if name != "final" and not name.startswith("soup-"):
                continue
            path = snapshots / f"{name}.pt"
            state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            if not (
                state["steps"] == step
                and state["tokens_seen"] == min(target, step * batch)
                and state["inventory"]["tokenizer"] == signature
                and state["model"]
            ):
                raise ValueError(f"Unexpected pretraining snapshot {path}")
            paths.append(path)
    if len(paths) != 6:
        raise ValueError("Require final and five soup snapshots")
    return paths


def evaluation(path):
    result = read(path)
    scores = tuple(result["metrics"][metric] for metric in METRICS)
    if result["count"] != 500 or not all(0 <= x <= 1 for x in scores):
        raise ValueError(f"Invalid evaluation of 500 validation tasks: {path}")
    return scores


def winner(paths):
    return max(MODELS, key=lambda name: evaluation(paths[name]))


def check_training(directory, mode):
    with (directory / "metrics.jsonl").open() as f:
        row = None
        for line in f:
            row = json.loads(line)
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"Nonfinite training metric: {directory}")
    if not row or "val_loss" not in row or row["trainable_parameters"] < 1:
        raise ValueError(f"Missing final validation for {directory}")
    state = torch.load(
        directory / "final.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    if row["step"] != state["steps"] or not state["model"]:
        raise ValueError(f"Checkpoint step disagrees with {directory}/metrics.jsonl")
    for name, weight in state["model"].items():
        for piece in weight.reshape(-1).split(1 << 22):
            if not piece.isfinite().all():
                raise ValueError(f"Nonfinite weight {directory}/{name}")
    if mode == "dpo" and not (
        0 <= row["val_accuracy"] <= 1 and math.isfinite(row["val_reward_margin"])
    ):
        raise ValueError("Invalid DPO validation")
    summary = {
        k: row[k]
        for k in ("step", "loss", "val_loss", "trainable_fraction", "peak_memory_bytes")
    }
    for key in ("best_step", "best_val_loss"):
        if key in row:
            summary[key] = row[key]
    return summary


def check_soup():
    report = read(OUT / "model_soup.json")
    if Path(report["selected"]) != SOUP / "final_soup_weighted.pt":
        raise ValueError("Unexpected selected soup path")
    scores = report["comparisons"]
    if not scores or not all(
        math.isfinite(r[k]) for r in scores for k in ("en_bpb", "zh_bpb", "mean_bpb")
    ):
        raise ValueError("Missing or nonfinite soup comparison")
    if report["winner"] != min(scores, key=lambda r: r["mean_bpb"]):
        raise ValueError("Invalid soup winner")
    return report["winner"]


def verify_pairs():
    manifest = read(PAIRS / "manifest.json")
    total = 0
    for split in ("train", "val"):
        path = PAIRS / f"{split}.jsonl"
        record = manifest["splits"][split]
        with path.open("rb") as f:
            count = sum(1 for _ in f)
        if (
            not count
            or count != record["count"]
            or record["sha256"] != fingerprint(path)
        ):
            raise ValueError(f"DPO manifest mismatch: {path}")
        total += count
    if not 500 <= total <= 4000:
        raise ValueError("DPO pair count outside 500–4000")
    return {"pairs": total}


class Pipeline:
    def __init__(self, state_path, report_path, device, runner=subprocess.run):
        self.path = state_path
        self.report = report_path
        self.device = device
        self.runner = runner
        self.state = read(state_path) if state_path.exists() else {}

    def record(self, note):
        atomic_text(
            self.path, json.dumps(self.state, indent=2, ensure_ascii=False) + "\n"
        )
        lines = ["# 后训练接力进度", "", note, ""]
        for name, row in self.state.items():
            detail = json.dumps(row.get("summary", {}), ensure_ascii=False)
            lines.append(f"- **{name}** · {row['status']} · {detail}")
        atomic_text(self.report, "\n".join(lines) + "\n")

    def stage(self, name, module, args, inputs, outputs, verify, training=None):
        command = [
            sys.executable,
            "-u",
            "-m",
            module,
            *map(str, args),
            "--device",
            self.device,
        ]
        identity = {
            "command": list(command),
            "inputs": {str(p): fingerprint(p) for p in inputs},
        }
        prior = self.state.get(name)
        if prior and identity != prior["identity"]:
            raise ValueError(
                f"Inputs changed for {name}; inspect prior run before starting a new one"
            )
        if prior and prior["status"] == "complete":
            if prior["outputs"] != {str(p): fingerprint(p) for p in outputs}:
                raise ValueError(f"Completed artifacts changed for {name}")
            return
        if training and prior:
            if (training / "latest.pt").exists():
                command.append("--resume")
            elif (training / "metrics.jsonl").exists():
                # Failed before the first checkpoint. Preserve the abandoned log.
                (training / "metrics.jsonl").rename(
                    training / f"metrics-interrupted-{time.time_ns()}.jsonl"
                )
        self.state[name] = {"identity": identity, "status": "running"}
        self.record(f"执行 {name}")
        try:
            self.runner(command, check=True)
            summary = verify()
            files = {str(p): fingerprint(p) for p in outputs}
        except Exception as exc:
            self.state[name].update(status="failed", summary={"error": str(exc)})
            self.record(f"{name} 中止，请检查日志")
            raise
        self.state[name].update(status="complete", summary=summary, outputs=files)
        self.record(f"{name} 已验收")


def check_data(signature):
    general = read(GENERAL / "manifest.json")
    embodied = read(EMBODIED / "manifest.json")
    for directory, manifest, key, counts in (
        (GENERAL, general, "tokenizer", {"train": 200000, "val": 2000}),
        (
            EMBODIED,
            embodied,
            "tokenizer_sha256",
            {"train": 27500, "val": 500, "test_500": 500, "dpo_pool_4k": 4000},
        ),
    ):
        if manifest.get(key) != signature:
            raise ValueError(f"Training tokenizer mismatch: {directory}")
        for split, expected in counts.items():
            path = directory / f"{split}.jsonl"
            record = manifest["splits"][split]
            if record.get("sha256") != fingerprint(path):
                raise ValueError(f"Training data checksum mismatch: {path}")
            with path.open("rb") as stream:
                actual = sum(1 for line in stream if line.strip())
            if actual != expected or record.get("count", record.get("rows")) != actual:
                raise ValueError(f"Training data count mismatch: {path}")
    if embodied.get("replay_train_sha256") != general["splits"]["train"]["sha256"]:
        raise ValueError("Stage 2 replay does not match this Stage 1 training file")


def run(pipe, pid):
    pipe.record("等待主预训练结束并核验快照")
    wait_pid(pid)
    sig = fingerprint(TOKENIZER)
    paths = check_final(
        SNAPSHOTS,
        LOGS / "pretrain_main.jsonl",
        yaml.safe_load(Path("configs/pretrain_main.yaml").read_text()),
        sig,
    )
    check_data(sig)
    shards = []
    for lang in ("en", "zh"):
        path = DATA / f"val_{lang}" / "manifest.json"
        shards.extend([path, *(path.parent / s["file"] for s in read(path)["shards"])])
    base = SOUP / "final_soup_weighted.pt"
    pipe.stage(
        "Soup",
        "scripts.average_checkpoints",
        [],
        [*paths, *shards, TOKENIZER],
        [base, SOUP / "final_soup_uniform.pt", OUT / "model_soup.json"],
        check_soup,
    )

    def tune(name, checkpoint, dataset, mode, config_name):
        config_path = Path("configs") / f"{config_name}.yaml"
        cfg = yaml.safe_load(config_path.read_text())
        directory = POST / name
        args = [
            "--checkpoint",
            checkpoint,
            "--data-dir",
            dataset,
            "--output-dir",
            directory,
            "--lr",
            cfg["lora_lr" if mode == "lora" else "lr"],
            "--epochs",
            cfg["epochs"],
            "--batch-size",
            cfg["batch_size"],
            "--grad-accum",
            cfg["grad_accum"],
            "--eval-every",
            cfg["eval_every"],
        ]
        if "weight_decay" in cfg:
            args.extend(["--weight-decay", cfg["weight_decay"]])
        if "neftune_alpha" in cfg:
            args.extend(["--neftune-alpha", cfg["neftune_alpha"]])
        files = [
            directory / "final.pt",
            directory / "best.pt",
            directory / "metrics.jsonl",
        ]
        if mode == "dpo":
            files.append(directory / "reference.pt")
            module = "src.training.trainer_dpo"
        else:
            module = "src.training.trainer_sft"
            args.extend(["--mode", mode])
        if mode == "lora":
            for key, flag in (
                ("lora_r", "--lora-r"),
                ("lora_alpha", "--lora-alpha"),
                ("lora_dropout", "--lora-dropout"),
            ):
                if key in cfg:
                    args.extend([flag, cfg[key]])
            files.append(directory / "adapter.pt")
        inputs = [
            TOKENIZER,
            checkpoint,
            dataset / "train.jsonl",
            dataset / "val.jsonl",
            dataset / "manifest.json",
            config_path,
        ]
        pipe.stage(
            name,
            module,
            args,
            inputs,
            files,
            lambda: check_training(directory, mode),
            training=directory,
        )
        return directory / "final.pt"

    chat = tune("Chat-SFT", base, GENERAL, "full", "sft_general")
    for name, mode in zip(MODELS, ("full", "lora"), strict=True):
        tune(name, chat, EMBODIED, mode, "sft_embodied")
    results = {}
    val = EMBODIED / "val.jsonl"
    for name in MODELS:
        dest = POST / name / "validation_500.json"
        checkpoint = POST / name / "final.pt"
        pipe.stage(
            f"{name} validation",
            "src.eval.eval_embodied",
            ["--checkpoint", checkpoint, "--data", val, "--output", dest],
            [checkpoint, val, TOKENIZER],
            [dest],
            lambda dest=dest: dict(zip(METRICS, evaluation(dest), strict=True)),
        )
        results[name] = dest
    chosen = winner(results)
    checkpoint = POST / chosen / "final.pt"
    pool = EMBODIED / "dpo_pool_4k.jsonl"
    pipe.stage(
        "Preference pairs",
        "src.data.prepare_dpo",
        ["--checkpoint", checkpoint, "--pool", pool, "--output-dir", PAIRS],
        [
            checkpoint,
            *results.values(),
            pool,
            TOKENIZER,
            Path("configs/dpo_embodied.yaml"),
        ],
        [PAIRS / f for f in ("manifest.json", "train.jsonl", "val.jsonl")],
        verify_pairs,
    )
    tune("Embodied-DPO", checkpoint, PAIRS, "dpo", "dpo_embodied")
    pipe.record(f"Stage 2 验证胜出模型为 {chosen}。后训练已完成，等待人工检视。")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait-pid", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args(argv)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "posttrain.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.exit(2, "Another posttraining controller holds the lock.\n")
        pipe = Pipeline(
            LOGS / "posttrain_state.json", OUT / "posttrain_progress.md", args.device
        )
        try:
            run(pipe, args.wait_pid)
        except Exception as exc:
            pipe.record(f"接力中止，等待检查。{type(exc).__name__} · {exc}")
            raise


if __name__ == "__main__":
    main()
