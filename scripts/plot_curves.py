"""Render measured training, benchmark and error-analysis curves for the report."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.generate_final_report import (
    EMB,
    POST,
    TRAJECTORY,
    accuracy,
    collect,
    config,
    read_log,
)


def plot_all(root):
    root = Path(root)
    out = root / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    data = collect(root)
    log = read_log(root / "outputs/logs/pretrain_main.jsonl")
    train = [r for r in log if r["event"] == "train"]
    val = [r for r in log if r["event"] == "validation"]
    cfg = config(root / "configs/pretrain_main.yaml")

    def save(fig, name):
        fig.savefig(out / name, dpi=160, bbox_inches="tight")
        plt.close(fig)

    def pending(ax, message):
        ax.text(
            0.5,
            0.5,
            message,
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#536075",
        )

    def style(ax, ylabel):
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    fig, axes = plt.subplots(
        3, 1, figsize=(9, 7), height_ratios=[0.4, 2, 2], layout="constrained"
    )
    timeline, loss_ax, bpb_ax = axes
    fig.suptitle("Pretraining progress", x=0.065, ha="left", weight="bold")
    if cfg:
        total = cfg["target_tokens"] / 1e9
        step = cfg["global_tokens"]
        steps = (cfg["target_tokens"] + step - 1) // step
        boundary = (4 * steps // 5) * step / 1e9
        timeline.barh([0], [total], color="#e4e8ed", height=0.22)
        timeline.barh(
            [0],
            [train[-1]["tokens_seen"] / 1e9 if train else 0],
            color="#245f77",
            height=0.22,
        )
        timeline.axvline(boundary, color="#b24d2e", ls="--")
        timeline.set_title(
            f"WSD schedule   ·   Phase B starts at {boundary:.3f}B tokens",
            loc="left",
            fontsize=10,
        )
        timeline.set_xlim(0, total)
        if train and train[-1]["tokens_seen"] / 1e9 >= boundary:
            for ax in (loss_ax, bpb_ax):
                ax.axvline(boundary, color="#b24d2e", ls="--", label="Phase B")
    timeline.set_axis_off()
    if train:
        loss_ax.plot(
            [r["tokens_seen"] / 1e9 for r in train],
            [r["loss"] for r in train],
            lw=0.8,
            color="#245f77",
        )
    else:
        pending(loss_ax, "Awaiting training logs")
    if val:
        for lang, color in (("en", "#236778"), ("zh", "#b24d2e")):
            bpb_ax.plot(
                [r["tokens_seen"] / 1e9 for r in val],
                [r[lang]["bpb"] for r in val],
                "o-",
                label=lang.upper(),
                color=color,
            )
        bpb_ax.legend()
    else:
        pending(bpb_ax, "Awaiting validation")
    for ax, label in ((loss_ax, "Training loss"), (bpb_ax, "Validation bits / byte")):
        style(ax, label)
        ax.set_xlabel("Training tokens (billions)")
        if train:
            ax.set_xlim(0, train[-1]["tokens_seen"] / 1e9 * 1.02)
    save(fig, "pretrain_loss_and_bpb.png")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    fig.suptitle("Benchmark trajectory", x=0.065, ha="left", weight="bold")
    m = data["benchmarks"]
    bpbs = [[m[model][key] for model in TRAJECTORY] for key in ("en_bpb", "zh_bpb")]
    avgs = [accuracy(m[model]) for model in TRAJECTORY]
    for ax, series, labels, ylabel in (
        (axes[0], bpbs, ["EN", "ZH"], "Bits / byte"),
        (axes[1], [avgs], ["General accuracy"], "Mean accuracy (9 tasks)"),
    ):
        ax.axvspan(1.8, 4.2, color="#f7ede4", zorder=0)
        has_data = False
        for values, label in zip(series, labels, strict=True):
            if any(v is not None for v in values):
                ax.plot(
                    range(len(values)),
                    [np.nan if v is None else v for v in values],
                    "o-",
                    label=label,
                )
                has_data = True
        if has_data:
            ax.legend()
        else:
            pending(ax, "Awaiting benchmark measurements")
        ax.set_xticks(range(len(TRAJECTORY)), TRAJECTORY)
        style(ax, ylabel)
    save(fig, "benchmark_trajectory.png")

    models = ["Final-Soup", *POST]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    fig.suptitle("Post-training comparison", x=0.065, ha="left", weight="bold")
    available = False
    for i, (k, label) in enumerate(
        zip(
            [*EMB, "general"],
            [
                "Valid JSON",
                "Executable",
                "Step F1",
                "Refusal accuracy",
                "General accuracy",
            ],
            strict=True,
        )
    ):
        vals = [
            accuracy(m[model])
            if k == "general"
            else data["embodied"][model].get("metrics", {}).get(k)
            for model in models
        ]
        if any(v is not None for v in vals):
            ax.bar(
                np.arange(len(models)) + (i - 2) * 0.15,
                vals_to_array(vals),
                0.15,
                label=label,
            )
            available = True
    if available:
        ax.legend(fontsize=8)
    else:
        pending(ax, "Awaiting post-training evaluations")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylim(0, 1.05)
    style(ax, "Score")
    save(fig, "posttrain_comparison.png")

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    fig.suptitle("Embodied planning errors", x=0.065, ha="left", weight="bold")
    categories = sorted(
        {k for v in data["embodied"].values() for k in v.get("error_counts", {})}
    )
    if categories:
        bottom = np.zeros(len(models))
        for k in categories:
            vals = np.array(
                [
                    data["embodied"][model].get("error_counts", {}).get(k, 0)
                    for model in models
                ]
            )
            ax.bar(models, vals, bottom=bottom, label=k.replace("_", " "))
            bottom += vals
        ax.legend(fontsize=8)
    else:
        pending(ax, "Awaiting scored planning outputs")
    ax.set_xticks(range(len(models)), models)
    style(ax, "Errors (count)")
    save(fig, "embodied_error_analysis.png")


def vals_to_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    plot_all(parser.parse_args().root)
