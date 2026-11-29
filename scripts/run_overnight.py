"""Gate the first Phase 4 launch and supervise its first 20 steps from a separate tmux session."""

import argparse
import fcntl
import itertools
import json
import math
import os
import shlex
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LOGS = Path("outputs/logs")
MAIN = "hw3-pretrain"
EVENTS = LOGS / "pretrain_main.jsonl"
TRAIN_LOG = LOGS / "pretrain_main.log"
LAUNCH = LOGS / "overnight-launch.json"
REPORT = Path("outputs/overnight_progress.md")
PRODUCERS = {
    "ablation": "hw3-ablation",
    "full-shards": "hw3-full-shards",
    "phase4-ready": None,
}
MIN_RATE = 16_000


def atomic_text(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value, encoding="utf-8")
    tmp.replace(path)


def report(lines):
    now = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    body = "\n".join(["# 夜间训练进度", "", f"北京时间 {now}", "", *lines, ""])
    atomic_text(REPORT, body)
    print(body, flush=True)


def session_exists(name):
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", f"={name}"], check=False, capture_output=True
        ).returncode
        == 0
    )


def fresh(path, since):
    return path.exists() and path.stat().st_mtime >= since


def finished(job, session, since):
    marker = LOGS / f"{job}.exit"
    # A producer can finish between the liveness check and the marker read.
    alive = session is not None and session_exists(session)
    if fresh(marker, since) and (status := marker.read_text().strip()):
        if status != "0":
            raise RuntimeError(f"{job} 退出码 {status}，见 {LOGS / (job + '.log')}")
        return True
    if not alive:
        raise RuntimeError(f"{job} 缺少本轮成功标记 {marker}，生产任务已退出")
    return False


def artifact_summary(since):
    path = Path("outputs/ablation.json")
    figure = Path("report/figures/ablation_gpt2_vs_modern.png")
    if not fresh(path, since) or not fresh(figure, since) or not figure.stat().st_size:
        raise RuntimeError("缺少本轮消融结果或比较图")
    models = json.loads(path.read_text())["models"]
    lines = []
    comparison_tasks = models["classic_gpt2"]["benchmarks"].keys()
    for arch in ("classic_gpt2", "modern_gpt"):
        row = models[arch]
        if row["tokens"] != 350_000_000:
            raise ValueError(f"{arch} 消融实际训练量为 {row['tokens']:,} tokens")
        val = row["validation"][-1]
        if val["tokens"] != row["tokens"]:
            raise ValueError(f"{arch} 缺少消融结束时的验证记录")
        metrics = [
            val[lang][metric] for lang in ("en", "zh") for metric in ("loss", "bpb")
        ]
        results = row["benchmarks"]
        if not results or results.keys() != comparison_tasks:
            raise ValueError(f"{arch} 的消融评测任务不完整")
        acc = [results[name]["acc,none"] for name in comparison_tasks]
        if not all(math.isfinite(x) and x >= 0 for x in metrics) or not all(
            0 <= x <= 1 for x in acc
        ):
            raise ValueError(f"{arch} 消融评测值无效")
        lines.append(
            f"- {arch} 完成 350M tokens，英／中 BPB {metrics[1]:.3f}／{metrics[3]:.3f}，"
            "准确率 "
            + "、".join(
                f"{name} {v:.1%}" for name, v in zip(comparison_tasks, acc, strict=True)
            )
            + "。"
        )
    return lines


def shard_summary():
    import yaml

    from src.training.trainer_pretrain import (
        TrainingData,
        phase_budget,
        tokenizer_signature,
    )

    cfg = yaml.safe_load(Path("configs/pretrain_main.yaml").read_text())
    arch = yaml.safe_load(Path(cfg["model"]).read_text())
    data = TrainingData(
        "data/processed", arch["max_seq_len"], cfg["seed"], tokenizer_signature()
    )
    target, batch = cfg["target_tokens"], cfg["global_tokens"]
    data.check_budget(target, batch)
    counts = {}
    for phase, budget in phase_budget(target, batch).items():
        required = (budget * 105 + 99) // 100
        planned = cfg["prepare_tokens"][phase]
        shards = data.shards[phase]
        actual = int(shards.ends[-1])
        if (
            actual != sum(shards.manifest["counts"].values())
            or planned < required
            or actual < planned
        ):
            raise ValueError(
                f"{phase} 分片实际 {actual:,}，配置 {planned:,}，最低要求 {required:,}"
            )
        counts[phase] = actual
    return (
        f"- {Path(cfg['model']).stem} {cfg['precision'].upper()}，目标 {target:,} tokens。"
        + (
            f"A／B 分片分别有 {counts['A']:,}／{counts['B']:,} tokens，均已通过 105% 备料检查。"
        )
    )


def inspect_steps(path):
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if event.get("event") == "breaker":
                    raise RuntimeError("训练器已触发熔断：" + str(event.get("reason")))
                if event.get("event") != "train":
                    continue
                step = event["step"]
                if step != len(rows) + 1:
                    raise RuntimeError(f"训练日志步骤不连续，收到 step {step}")
                for key in (
                    "loss",
                    "grad_norm",
                    "peak_GB",
                    "peak_reserved_GB",
                    "graphs",
                    "seconds",
                    "tokens",
                    "tokens_s",
                    "tokens_seen",
                ):
                    if not math.isfinite(event[key]):
                        raise RuntimeError(f"step {step} 的 {key} 为 {event[key]}")
                for key, value in event.items():
                    if isinstance(value, (float, int)) and not math.isfinite(value):
                        raise RuntimeError(f"step {step} 的 {key} 为 {value}")
                if event["seconds"] <= 0 or event["tokens"] <= 0:
                    raise RuntimeError(f"step {step} 的训练量或耗时无效")
                rate = event["rolling_tokens_s"]
                if rate is not None and (not math.isfinite(rate) or rate < MIN_RATE):
                    raise RuntimeError(
                        f"step {step} 稳态吞吐 {rate:,.0f} tokens/s，门槛 {MIN_RATE:,}"
                    )
                rows.append(event)
                if step == 20:
                    break
    result = {"steps": len(rows)}
    if len(rows) == 20:
        # Match the trainer: exclude cold startup and every graph-capture step.
        timed = [
            row
            for prev, row in itertools.pairwise(rows)
            if prev["graphs"] == row["graphs"]
        ]
        if not any(row["rolling_tokens_s"] is not None for row in timed):
            raise RuntimeError("前 20 步缺少稳态吞吐记录")
        rate = sum(row["tokens"] for row in timed) / sum(
            row["seconds"] for row in timed
        )
        if rate < MIN_RATE:
            raise RuntimeError(
                f"前 20 步内的稳态平均吞吐 {rate:,.0f} tokens/s，门槛 {MIN_RATE:,}"
            )
        result.update(
            steady=rate,
            first_loss=statistics.mean(row["loss"] for row in rows[:5]),
            last_loss=statistics.mean(row["loss"] for row in rows[-5:]),
            peak=max(row["peak_GB"] for row in rows),
            reserved=max(row["peak_reserved_GB"] for row in rows),
            graphs=max(row["graphs"] for row in rows),
            grad=max(row["grad_norm"] for row in rows),
            tokens=rows[-1]["tokens_seen"],
        )
    return result


def launch(since):
    if LAUNCH.exists():
        prior = json.loads(LAUNCH.read_text())
        if prior["since"] == since and owned_session(prior["id"]):
            return prior["id"]
        raise RuntimeError(f"已有主训练启动记录 {LAUNCH}，停止重复启动")
    if (
        session_exists(MAIN)
        or EVENTS.exists()
        or TRAIN_LOG.exists()
        or Path("checkpoints/pretrain/latest.pt").exists()
    ):
        raise RuntimeError("已存在主训练会话、日志或检查点，请核对后处理")
    # Write the launch intent first. A crash in the dispatch window fails closed.
    atomic_text(LAUNCH, json.dumps({"since": since, "id": None}))
    shell = (
        "source /data/miniconda3/etc/profile.d/conda.sh && conda activate llm-scratch && "
        "export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 "
        "HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 && "
        "export TORCHINDUCTOR_COMPILE_THREADS=6 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 && "
        "exec python -u -m src.training.trainer_pretrain"
    )
    # Redirect the whole command, including activation failures.
    command = f"exec bash -c {shlex.quote(shell)} >{shlex.quote(str(TRAIN_LOG))} 2>&1"
    proc = subprocess.run(
        [
            "tmux",
            "new-session",
            "-dP",
            "-F",
            "#{session_id}",
            "-s",
            MAIN,
            "-c",
            str(ROOT),
            command,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    session_id = proc.stdout.strip()
    if not session_id.startswith("$") or not session_id[1:].isdigit():
        raise RuntimeError(f"tmux 返回的主训练会话 ID 无效 {session_id!r}")
    atomic_text(LAUNCH, json.dumps({"since": since, "id": session_id}))
    return session_id


def owned_session(session_id):
    if not session_id:
        return False
    proc = subprocess.run(
        ["tmux", "display-message", "-p", "-t", f"={MAIN}:", "#{session_id}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0 and proc.stdout.strip() == session_id


def supervise(since):
    lines = []
    session_id = None
    try:
        while True:
            states = [
                finished(job, session, since) for job, session in PRODUCERS.items()
            ]
            if all(states):
                break
            time.sleep(15)
        lines.extend(artifact_summary(since))
        lines.append(shard_summary())
        session_id = launch(since)
        report(["**阶段 3 与备料验收通过，正在观察主训练前 20 步。**", "", *lines])
        while True:
            if not owned_session(session_id):
                detail = []
                if TRAIN_LOG.exists():
                    with TRAIN_LOG.open("rb") as handle:
                        handle.seek(max(0, TRAIN_LOG.stat().st_size - 2048))
                        detail = (
                            handle.read()
                            .decode(errors="replace")
                            .strip()
                            .splitlines()[-1:]
                        )
                raise RuntimeError(f"主训练会话提前退出。{' '.join(detail)}")
            info = inspect_steps(EVENTS)
            if info["steps"] == 20:
                break
            time.sleep(10)
        probe = json.loads(Path("outputs/optimized_probe.json").read_text())[
            "candidates"
        ]["600m_fp8"]
        observation = "下降" if info["last_loss"] < info["first_loss"] else "持平或上升"
        lines.extend(
            [
                (
                    f"- 已完成 20 步、{info['tokens']:,} tokens。稳态吞吐 {info['steady']:,.0f} tokens/s，"
                    f"探针为 {probe['tokens_s']:,.0f}，熔断线 {MIN_RATE:,}。"
                ),
                (
                    f"- 计算图 {info['graphs']}（预期 1）；峰值显存（已分配／已保留）{info['peak']:.2f}／{info['reserved']:.2f} GB。"
                    f"同档探针已分配 {probe['peak_GB']:.2f} GB。"
                ),
                (
                    f"- 首／末 5 步平均 loss {info['first_loss']:.4f}／{info['last_loss']:.4f}（{observation}），"
                    f"裁剪前最大梯度范数 {info['grad']:.3f}。"
                ),
            ]
        )
        if info["graphs"] != 1:
            lines.append("- 计算图数量偏离单图预期，请核对编译日志。")
        if info["peak"] > 55 or info["peak"] < min(45, probe["peak_GB"]) - 1:
            lines.append("- 已分配显存峰值偏离本轮约 45–55 GB 的预期，请与探针核对。")
        report(["**前 20 步吞吐与有限值检查通过。主训练继续运行。**", "", *lines])
        return 0
    except Exception as exc:  # noqa: BLE001 — every unattended failure needs a report
        if owned_session(session_id):
            stop = subprocess.run(
                ["tmux", "kill-session", "-t", session_id],
                check=False,
                capture_output=True,
                text=True,
            )
            if stop.returncode and owned_session(session_id):
                lines.append(f"- 主训练会话仍存在，停止命令失败：{stop.stderr.strip()}")
        report(
            [
                f"**夜间训练链已停止。** {type(exc).__name__} — {exc}",
                "",
                *lines,
                f"- 日志目录 `{LOGS}`，主训练输出 `{TRAIN_LOG}`。",
            ]
        )
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--since",
        required=True,
        type=float,
        help="Unix timestamp immediately before this run's prerequisite jobs",
    )
    args = parser.parse_args()
    if not math.isfinite(args.since) or not 0 < args.since <= time.time():
        parser.error("--since must be a past positive Unix timestamp")
    os.chdir(ROOT)
    LOGS.mkdir(exist_ok=True, parents=True)
    with (LOGS / "overnight.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "本轮夜间控制器正在运行。\n")
        return supervise(args.since)


if __name__ == "__main__":
    raise SystemExit(main())
