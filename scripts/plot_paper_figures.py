"""Generate publication-grade vector PDF figures for the Embodied-GPT CCF/NeurIPS report.

Visual system modeled 1:1 on:
  - NeurIPS 2025 Best Paper: Gated Attention for Large Language Models (arXiv:2505.06708)
    (pastel Morandi palette, 3-panel teaser with modular schematic + dual delta bars +
    smoothed training loss, and 3-panel diagnostic distributions with dashed callouts).
  - NeurIPS 2024 Best Paper: Visual Autoregressive Modeling (VAR, arXiv:2404.02905)
    (split-column 2-stage pipeline schematic and bubble scaling Pareto chart).
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import torch
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF_DIR = ROOT / "report/latex/figures"
PREVIEW_DIR = Path(
    "/home/hx/.gemini/antigravity/brain/2f08f73f-8caf-48be-b3ff-9b593ccb4c3d/scratch/fig_preview"
)

# Exact Morandi academic palette extracted from NeurIPS 2025 Best Paper (arXiv:2505.06708)
C_BLUE = "#8CA8CC"
C_BLUE_DARK = "#3F648F"
C_BLUE_LIGHT = "#D5E1EF"
C_LAV = "#D4C2DE"
C_LAV_DARK = "#7D6094"
C_LAV_LIGHT = "#EDE4F2"
C_GREEN = "#9EC9A8"
C_GREEN_DARK = "#4A8458"
C_GREEN_LIGHT = "#DCEEE0"
C_PEACH = "#E2A994"
C_PEACH_DARK = "#B56248"
C_PEACH_LIGHT = "#F5DFD7"
C_ROSE = "#E8B7D2"
C_ROSE_DARK = "#A85984"
C_CREAM = "#F6EBBE"
C_CREAM_DARK = "#B59C3E"
C_PERI = "#C0CCE4"
C_GRAY = "#9E9E9E"
C_GRAY_LIGHT = "#D8D8D8"
C_DARK = "#2B2D33"
C_RED = "#C84B4B"
C_BG_VAR = "#F2F3F7"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 3,
            "ps.fonttype": 3,
            "axes.edgecolor": "#444850",
            "axes.linewidth": 0.85,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
            "text.color": C_DARK,
            "axes.labelsize": 9.2,
            "axes.titlesize": 10.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_PDF_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_PDF_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


def draw_rbox(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str = "#555A64",
    lw: float = 0.9,
    fontsize: float = 8.0,
    bold: bool = False,
    pad: float = 0.012,
    zorder: int = 3,
    text_color: str = C_DARK,
    ls: str = "-",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    if text:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=text_color,
            zorder=zorder + 1,
            linespacing=1.22,
        )


def draw_trapezoid(ax, cx: float, y0: float, w_bot: float, w_top: float, h: float, label: str, sub: str) -> None:
    # Layered shadow copies like NeurIPS 2025 Gated Attention Fig. 1
    for dx, dy, alpha in [(0.024, 0.016, 0.35), (0.012, 0.008, 0.55)]:
        pts = [
            (cx - w_bot / 2 + dx, y0 + dy),
            (cx + w_bot / 2 + dx, y0 + dy),
            (cx + w_top / 2 + dx, y0 + h + dy),
            (cx - w_top / 2 + dx, y0 + h + dy),
        ]
        ax.add_patch(Polygon(pts, closed=True, fc="#F8F9FA", ec="#A0A5AE", lw=0.7, alpha=alpha, zorder=2))
    pts = [
        (cx - w_bot / 2, y0),
        (cx + w_bot / 2, y0),
        (cx + w_top / 2, y0 + h),
        (cx - w_top / 2, y0 + h),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc="white", ec="#444850", lw=1.0, zorder=3))
    ax.text(cx, y0 + h * 0.52, label, ha="center", va="center", fontsize=8.8, zorder=4)
    ax.text(cx, y0 - 0.032, sub, ha="center", va="top", fontsize=7.0, color="#4A4F59", zorder=4)


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "#383C44", lw: float = 1.0, zorder: int = 4) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_length=0.45,head_width=0.25", "color": color, "lw": lw},
        zorder=zorder,
    )


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def load_pretrain_log() -> tuple[np.ndarray, np.ndarray]:
    tokens, losses = [], []
    with (ROOT / "outputs/logs/pretrain_main.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("event") == "train" and r.get("loss") is not None:
                tokens.append(r["tokens_seen"] / 1e9)
                losses.append(r["loss"])
    return np.array(tokens), np.array(losses)


def ema(vals: np.ndarray, alpha: float = 0.02) -> np.ndarray:
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        out[i] = alpha * vals[i] + (1.0 - alpha) * out[i - 1]
    return out


# ==============================================================================
# Figure 1: 1:1 Replica of NeurIPS 2025 Best Paper (Gated Attention) Fig. 1
# Left: Modern-GPT 594M Block | Middle: 2-row Delta Bars | Right: 10.1B Loss
# ==============================================================================
def make_fig1() -> None:
    summary = load_json("outputs/benchmark_summary.json")
    bm = summary["benchmarks"]
    toks, losses = load_pretrain_log()

    fig = plt.figure(figsize=(13.2, 4.35))
    gs = gridspec.GridSpec(
        2,
        3,
        width_ratios=[1.12, 1.02, 1.15],
        height_ratios=[1.0, 1.0],
        wspace=0.24,
        hspace=0.14,
    )

    # --- Panel (a) Left: Modern-GPT 594M Architecture Schematic ---
    ax_l = fig.add_subplot(gs[:, 0])
    ax_l.set_xlim(0, 1)
    ax_l.set_ylim(-0.045, 1.0)
    ax_l.axis("off")

    ax_l.text(
        0.50,
        0.98,
        "(a) Modern-GPT 核心层架构 (594M · 30 层)",
        ha="center",
        va="top",
        fontsize=9.2,
        fontweight="bold",
    )

    # Top: SwiGLU + Output
    draw_rbox(ax_l, 0.14, 0.835, 0.72, 0.082, "SwiGLU FFN  (d_ff = 3584)  +  残差连接", fc=C_GREEN_LIGHT, ec=C_GREEN_DARK, lw=1.0, fontsize=7.8, bold=True)
    draw_rbox(ax_l, 0.27, 0.725, 0.46, 0.060, "Pre-RMSNorm  +  W_o 输出投影", fc="#F7F8FA", ec="#555A64", lw=0.9, fontsize=7.6)
    draw_rbox(ax_l, 0.34, 0.618, 0.32, 0.058, "Concat (20 头)", fc=C_CREAM, ec=C_CREAM_DARK, lw=0.95, fontsize=7.8, bold=True)

    # Stacked SDPA box (signature NeurIPS 2025 Best Paper shadow layers)
    for dx, dy in [(0.024, 0.018), (0.012, 0.009)]:
        ax_l.add_patch(
            FancyBboxPatch(
                (0.06 + dx, 0.455 + dy),
                0.88,
                0.090,
                boxstyle="round,pad=0.01,rounding_size=0.02",
                fc=C_LAV_LIGHT,
                ec=C_LAV_DARK,
                lw=0.7,
                alpha=0.55,
                zorder=2,
            )
        )
    draw_rbox(
        ax_l,
        0.06,
        0.455,
        0.88,
        0.090,
        "分组查询缩放点积注意力  GQA-SDPA (20:4)",
        fc=C_LAV,
        ec=C_LAV_DARK,
        lw=1.05,
        fontsize=8.0,
        bold=True,
        zorder=3,
    )

    # Circular operator pills (QK-Norm + RoPE on Q/K, KV-Cache on V)
    circles = [
        (0.18, 0.352, "QK-Norm\n+RoPE", C_ROSE, C_ROSE_DARK),
        (0.50, 0.352, "QK-Norm\n+RoPE", C_BLUE_LIGHT, C_BLUE_DARK),
        (0.82, 0.352, "GQA\nKV共享", C_GREEN_LIGHT, C_GREEN_DARK),
    ]
    for cx, cy, txt, fc, ec in circles:
        for dx, dy in [(0.014, 0.008), (0.007, 0.004)]:
            ax_l.add_patch(mpatches.Ellipse((cx + dx, cy + dy), 0.21, 0.092, fc=fc, ec=ec, lw=0.6, alpha=0.45, zorder=2))
        ax_l.add_patch(mpatches.Ellipse((cx, cy), 0.21, 0.092, fc=fc, ec=ec, lw=1.0, zorder=3))
        ax_l.text(cx, cy, txt, ha="center", va="center", fontsize=6.7, fontweight="bold", zorder=4, linespacing=1.05)

    # Bottom: Q/K/V trapezoids
    draw_trapezoid(ax_l, 0.18, 0.148, 0.23, 0.135, 0.098, "$W_q$", "Query (20头)")
    draw_trapezoid(ax_l, 0.50, 0.148, 0.23, 0.135, 0.098, "$W_k$", "Key (4头)")
    draw_trapezoid(ax_l, 0.82, 0.148, 0.23, 0.135, 0.098, "$W_v$", "Value (4头)")

    # Bottom input pill (generous clearance below Query/Key/Value sublabels)
    draw_rbox(
        ax_l,
        0.07,
        -0.025,
        0.86,
        0.058,
        "Pre-RMSNorm  ←  Tied Embedding (V = 49,152, d = 1280)",
        fc=C_PEACH_LIGHT,
        ec=C_PEACH_DARK,
        lw=0.9,
        fontsize=7.0,
        bold=True,
    )

    # Arrows
    for cx in (0.18, 0.50, 0.82):
        draw_arrow(ax_l, cx, 0.246, cx, 0.303)
        draw_arrow(ax_l, cx, 0.400, cx, 0.450)
    draw_arrow(ax_l, 0.50, 0.555, 0.50, 0.610)
    draw_arrow(ax_l, 0.50, 0.684, 0.50, 0.718)
    draw_arrow(ax_l, 0.50, 0.793, 0.50, 0.828)
    ax_l.text(0.02, 0.648, "关键改进:\n• RoPE θ=100k\n• FP8 + Liger", fontsize=6.8, color="#444850", va="center")

    # --- Panel (b) Middle: 2-row baseline-anchored delta bars (exact ga_fig1 layout!) ---
    ax_mt = fig.add_subplot(gs[0, 1])
    ax_mb = fig.add_subplot(gs[1, 1], sharex=ax_mt)

    stages = ["5B", "7.5B", "Final", "LoRA", "DPO"]
    stage_keys = ["5B", "7.5B", "Final", "Embodied-LoRA", "Embodied-DPO"]
    colors = [C_PERI, C_GREEN, C_BLUE, C_ROSE, C_PEACH]
    x = np.arange(len(stages))

    base_bpb = bm["2.5B"]["en_bpb"]
    bpb_vals = [bm[k]["en_bpb"] for k in stage_keys]
    bpb_deltas = [v - base_bpb for v in bpb_vals]

    ax_mt.axhline(base_bpb, color=C_DARK, ls="--", lw=1.0, zorder=4, label="2.5B 基线")
    bars_t = ax_mt.bar(x, bpb_deltas, bottom=base_bpb, width=0.66, color=colors, edgecolor="none", zorder=3)
    for bar, d, k in zip(bars_t, bpb_deltas, stages):
        bar.set_label(k)
        ax_mt.text(
            bar.get_x() + bar.get_width() / 2,
            base_bpb + d / 2,
            f"{d:.3f}",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold" if k in ("Final", "DPO") else "normal",
            color=C_DARK,
        )
    ax_mt.set_ylim(0.815, 0.975)
    ax_mt.set_ylabel("EN BPB ↓", fontsize=8.8)
    ax_mt.set_title("(b) 相对 2.5B 基线的性能增益", fontsize=9.2, fontweight="bold", pad=6)
    ax_mt.tick_params(labelbottom=False, length=3)
    ax_mt.grid(axis="y", color="#EAECEF", lw=0.6, zorder=0)
    ax_mt.legend(loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.5, handlelength=1.1, columnspacing=0.8)

    base_arce = bm["2.5B"]["arc_easy"] * 100
    arce_vals = [bm[k]["arc_easy"] * 100 for k in stage_keys]
    arce_deltas = [v - base_arce for v in arce_vals]

    ax_mb.axhline(base_arce, color=C_DARK, ls="--", lw=1.0, zorder=4)
    bars_b = ax_mb.bar(x, arce_deltas, bottom=base_arce, width=0.66, color=colors, edgecolor="none", zorder=3)
    for bar, d, k in zip(bars_b, arce_deltas, stages):
        ax_mb.text(
            bar.get_x() + bar.get_width() / 2,
            base_arce + d / 2,
            f"+{d:.1f}",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold" if k in ("Final", "DPO") else "normal",
            color=C_DARK,
        )
    ax_mb.set_ylim(41.5, 59.5)
    ax_mb.set_ylabel("ARC-Easy (%) ↑", fontsize=8.8)
    ax_mb.set_xticks(x)
    ax_mb.set_xticklabels(stages, fontsize=8.2)
    ax_mb.grid(axis="y", color="#EAECEF", lw=0.6, zorder=0)

    # --- Panel (c) Right: 10.11B Pretraining Loss Curve (exact ga_fig1 right layout!) ---
    ax_r = fig.add_subplot(gs[:, 2])
    # Downsample slightly for crisp fast PDF rendering (every 4th step + exact end)
    idx = np.arange(0, len(toks), 4)
    if idx[-1] != len(toks) - 1:
        idx = np.append(idx, len(toks) - 1)
    t_sub = toks[idx]
    l_raw = losses[idx]
    l_smooth = ema(losses, alpha=0.015)[idx]

    # Focus y-range after initial warmup drop (tokens >= 0.05B) like ga_fig1 right
    mask = t_sub >= 0.05
    ax_r.plot(t_sub[mask], l_raw[mask], color=C_GRAY, alpha=0.45, lw=0.7, label="原始步损失 (FP8)")
    ax_r.plot(t_sub[mask], l_smooth[mask], color=C_BLUE_DARK, lw=1.6, label="EMA 平滑损失 (594M)")
    ax_r.axvline(8.091, color=C_PEACH_DARK, ls="--", lw=1.15, label="Phase B 退火 (8.09B)")
    ax_r.axvspan(8.091, 10.114, color=C_PEACH_LIGHT, alpha=0.35, zorder=0)

    ax_r.annotate(
        "Phase B 退火悬崖\nLoss 2.82 → 2.44\n(0 NaN / 138.4h)",
        xy=(8.15, 2.66),
        xytext=(4.35, 3.62),
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": C_PEACH_DARK, "lw": 0.8},
        arrowprops={"arrowstyle": "->", "color": C_PEACH_DARK, "lw": 0.95, "connectionstyle": "arc3,rad=-0.15"},
    )

    ax_r.set_xlim(0, 10.35)
    ax_r.set_ylim(2.30, 4.75)
    ax_r.set_xlabel("预训练累计 Tokens (十亿 / B)", fontsize=8.8)
    ax_r.set_ylabel("交叉熵训练损失 (Loss ↓)", fontsize=8.8)
    ax_r.set_title("(c) 10.11B Tokens FP8 WSD 预训练轨迹", fontsize=9.2, fontweight="bold", pad=6)
    ax_r.grid(color="#EAECEF", lw=0.6)
    ax_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=7.4)

    save_fig(fig, "fig1_teaser")


# ==============================================================================
# Figure 2: 1:1 Replica of NeurIPS 2024 Best Paper (VAR) Fig. 4 Split Pipeline
# in NeurIPS 2025 Best Paper Morandi Palette
# ==============================================================================
def make_fig2() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 4.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Vertical dashed divider (signature VAR Fig. 4)
    ax.plot([0.485, 0.485], [0.03, 0.96], color="#888D96", ls="-.", lw=1.15)

    # Left stage header
    ax.text(0.24, 0.96, "阶段一：双语语料工程、10.11B FP8 预训练与权重融合", ha="center", va="top", fontsize=9.6, fontweight="bold")
    ax.text(0.24, 0.905, "（自研 49,152 双语 BPE · WSD 两阶段课程 · 单卡 RTX 6000D）", ha="center", va="top", fontsize=7.6, color="#555A64")

    # Right stage header
    ax.text(0.745, 0.96, "阶段二：多阶段指令微调与具身规划强 KL/NLL 对齐", ha="center", va="top", fontsize=9.6, fontweight="bold")
    ax.text(0.745, 0.905, "（通用对话激活 → Full/LoRA 对照 → 在线难负例 DPO 闭环）", ha="center", va="top", fontsize=7.6, color="#555A64")

    # --- LEFT SIDE ---
    # Row 1: 4 data sources (clean horizontal spacing with pad=0.007)
    srcs = [
        (0.012, "FineWeb-Edu\n(EN 教育)", C_BLUE_LIGHT, C_BLUE_DARK),
        (0.128, "Cosmopedia\n(合成教材)", C_LAV_LIGHT, C_LAV_DARK),
        (0.244, "OpenCSG-v2\n(ZH 教育)", C_PEACH_LIGHT, C_PEACH_DARK),
        (0.360, "Wikipedia\n(EN/ZH 百科)", C_CREAM, C_CREAM_DARK),
    ]
    for sx, txt, fc, ec in srcs:
        draw_rbox(ax, sx, 0.725, 0.098, 0.105, txt, fc=fc, ec=ec, lw=0.9, fontsize=6.8, bold=True, pad=0.007)

    # Row 2: BPE Tokenizer
    draw_rbox(
        ax,
        0.025,
        0.535,
        0.425,
        0.100,
        "双语 Byte-Level BPE 分词器 (词表 V = 49,152)\nEN: 4.35 B/tok · ZH: 4.28 B/tok（中文压缩比 GPT-2 提升 3.07×）",
        fc=C_CREAM,
        ec=C_CREAM_DARK,
        lw=0.95,
        fontsize=7.1,
        pad=0.008,
    )
    for sx in (0.061, 0.177, 0.293, 0.409):
        draw_arrow(ax, sx, 0.715, sx, 0.646, lw=0.85)

    # Row 3: Phase A & Phase B curriculum
    draw_rbox(
        ax,
        0.015,
        0.315,
        0.200,
        0.130,
        "Phase A 稳定平台期\n8.09B Tokens (80%)\n配比 60 / 5 / 35 · 恒定峰值 LR",
        fc=C_BLUE_LIGHT,
        ec=C_BLUE_DARK,
        lw=0.95,
        fontsize=6.9,
        pad=0.008,
    )
    draw_rbox(
        ax,
        0.252,
        0.315,
        0.205,
        0.130,
        "Phase B 高质去污染退火\n2.02B Tokens (20%)\n配比 50 / 12 / 34 / 4 · 1-sqrt 衰减",
        fc=C_PEACH_LIGHT,
        ec=C_PEACH_DARK,
        lw=0.95,
        fontsize=6.9,
        pad=0.008,
    )
    draw_arrow(ax, 0.145, 0.524, 0.120, 0.456)
    draw_arrow(ax, 0.335, 0.524, 0.355, 0.456)
    draw_arrow(ax, 0.225, 0.380, 0.243, 0.380)

    # Row 4: Pretrain + Soup
    draw_rbox(
        ax,
        0.015,
        0.065,
        0.238,
        0.155,
        "594M Modern-GPT FP8 预训练\n19,291 步 · 20,311 tok/s · 138.4h\nLiger 融合损失 · 全程 0 NaN",
        fc=C_LAV,
        ec=C_LAV_DARK,
        lw=1.05,
        fontsize=7.0,
        bold=True,
        pad=0.008,
    )
    draw_rbox(
        ax,
        0.292,
        0.065,
        0.165,
        0.155,
        "尾部 Model Soup\n5 快照网格加权搜索\nFinal-Soup\nEN 0.852 / ZH 1.004",
        fc=C_GREEN_LIGHT,
        ec=C_GREEN_DARK,
        lw=1.0,
        fontsize=6.9,
        bold=True,
        pad=0.008,
    )
    draw_arrow(ax, 0.120, 0.304, 0.120, 0.232)
    draw_arrow(ax, 0.355, 0.304, 0.205, 0.232)
    draw_arrow(ax, 0.263, 0.142, 0.283, 0.142)

    # Bridge arrow across the center divider
    draw_arrow(ax, 0.466, 0.142, 0.512, 0.760, color=C_BLUE_DARK, lw=1.25)

    # --- RIGHT SIDE ---
    # Row 1: Stage 2.1 Chat-SFT
    draw_rbox(
        ax,
        0.520,
        0.700,
        0.460,
        0.130,
        "Stage 1 通用双语 Chat-SFT（200k 样本 × 2 ep · NEFTune α=5）\nSmolTalk (110k EN) + Magpie-Qwen2 (81k ZH) + BELLE (9k ZH) → val_loss = 1.263",
        fc=C_BLUE_LIGHT,
        ec=C_BLUE_DARK,
        lw=0.95,
        fontsize=7.0,
        pad=0.008,
    )

    # Row 2: Parallel Full-SFT vs LoRA-SFT
    draw_rbox(
        ax,
        0.520,
        0.460,
        0.212,
        0.150,
        "Stage 2a Embodied-Full\n全参数 594M (100%)\n22k 具身 + 5.5k 通用回放\nOOD 可执行 70.70% · 拒答 94.29%",
        fc=C_PEACH_LIGHT,
        ec=C_PEACH_DARK,
        lw=0.95,
        fontsize=6.8,
        pad=0.008,
    )
    draw_rbox(
        ax,
        0.760,
        0.460,
        0.220,
        0.150,
        "Stage 2b Embodied-LoRA ★\n低秩 r=32 / α=64 (仅 3.55% 参数)\n22k 具身 + 5.5k 通用回放\nOOD 可执行 73.72% · 拒答 97.14%",
        fc=C_GREEN,
        ec=C_GREEN_DARK,
        lw=1.1,
        fontsize=6.8,
        bold=True,
        pad=0.008,
    )
    draw_arrow(ax, 0.626, 0.688, 0.626, 0.622)
    draw_arrow(ax, 0.870, 0.688, 0.870, 0.622)

    # Row 3: On-policy DPO mining + Strong KL/NLL DPO v4
    draw_rbox(
        ax,
        0.520,
        0.238,
        0.212,
        0.142,
        "在线难负例偏好对挖掘\n4k 题 × 4 采样 + T=1.0 补采\n共 1,935 对（1,501 纯在线）\n按符号校验严重度排序",
        fc=C_ROSE,
        ec=C_ROSE_DARK,
        lw=0.95,
        fontsize=6.8,
        pad=0.008,
    )
    draw_rbox(
        ax,
        0.760,
        0.238,
        0.220,
        0.142,
        "Stage 3 强 KL/NLL 锚定 DPO v4\nβ=1.0, λ_NLL=10, lr=1e-7\n1 Epoch · KL 偏移 Δ=3.2 nats\n验证偏好准确率 94.85%",
        fc=C_BLUE,
        ec=C_BLUE_DARK,
        lw=1.1,
        fontsize=6.8,
        bold=True,
        pad=0.008,
    )
    draw_arrow(ax, 0.870, 0.448, 0.626, 0.392, lw=1.0)
    draw_arrow(ax, 0.870, 0.448, 0.870, 0.392, lw=1.0)
    draw_arrow(ax, 0.742, 0.309, 0.751, 0.309)

    # Row 4: Closed-loop verification banner
    draw_rbox(
        ax,
        0.520,
        0.045,
        0.460,
        0.122,
        "Embodied-DPO 闭环符号仿真与离线评测（168 通用格 + 500 OOD 具身题）\nJSON 99.8% · 可执行 74.19% (最优) · 拒答 98.57% (最优) · 0 幻觉 · 通用 +0.12%",
        fc=C_CREAM,
        ec=C_CREAM_DARK,
        lw=1.1,
        fontsize=6.6,
        bold=True,
        pad=0.008,
    )
    draw_arrow(ax, 0.870, 0.226, 0.785, 0.178)

    save_fig(fig, "fig2_pipeline")


# ==============================================================================
# Figure 3: 123M Architecture Ablation + 594M FP8 vs BF16 Stability Probe
# ==============================================================================
def make_fig3() -> None:
    ab = load_json("outputs/ablation.json")
    st = load_json("outputs/594m_stability.json")["stability"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85), gridspec_kw={"width_ratios": [1.05, 0.95, 1.1], "wspace": 0.28})

    # (a) Ablation Validation BPB Curves (skip step 0 init 3.8 for clarity; start from 65M)
    ax = axes[0]
    c_val = ab["models"]["classic_gpt2"]["validation"][1:]
    m_val = ab["models"]["modern_gpt"]["validation"][1:]
    tx = [p["tokens"] / 1e6 for p in c_val]

    ax.plot(tx, [p["en"]["bpb"] for p in c_val], color=C_BLUE_DARK, ls="--", marker="s", ms=4.2, lw=1.4, label="Classic GPT-2 (EN)")
    ax.plot(tx, [p["en"]["bpb"] for p in m_val], color=C_BLUE_DARK, ls="-", marker="o", ms=4.5, lw=1.8, label="Modern-GPT (EN)")
    ax.plot(tx, [p["zh"]["bpb"] for p in c_val], color=C_PEACH_DARK, ls="--", marker="s", ms=4.2, lw=1.4, label="Classic GPT-2 (ZH)")
    ax.plot(tx, [p["zh"]["bpb"] for p in m_val], color=C_PEACH_DARK, ls="-", marker="o", ms=4.5, lw=1.8, label="Modern-GPT (ZH)")

    ax.annotate("-0.126", xy=(350, m_val[-1]["en"]["bpb"]), xytext=(272, 1.13), fontsize=7.6, fontweight="bold", color=C_BLUE_DARK,
                arrowprops={"arrowstyle": "->", "color": C_BLUE_DARK, "lw": 0.85})
    ax.annotate("-0.168", xy=(350, m_val[-1]["zh"]["bpb"]), xytext=(265, 1.98), fontsize=7.6, fontweight="bold", color=C_PEACH_DARK,
                arrowprops={"arrowstyle": "->", "color": C_PEACH_DARK, "lw": 0.85})
    ax.set_xlabel("同数据消融训练量 (百万 Tokens)")
    ax.set_ylabel("验证集 Bits / Byte ↓")
    ax.set_title("(a) 123M 架构消融：验证集 BPB", fontweight="bold", pad=6)
    ax.set_ylim(1.08, 2.68)
    ax.grid(color="#EAECEF", lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=7.1)

    # (b) Downstream Accuracy Ablation Bars
    ax = axes[1]
    tasks = ["HellaSwag", "PIQA", "ARC-Easy", "C-Eval\n计组"]
    keys = ["hellaswag", "piqa", "arc_easy", "ceval-valid_computer_architecture"]
    c_acc = [ab["models"]["classic_gpt2"]["benchmarks"][k]["acc,none"] * 100 for k in keys]
    m_acc = [ab["models"]["modern_gpt"]["benchmarks"][k]["acc,none"] * 100 for k in keys]
    x = np.arange(len(tasks))
    w = 0.36
    b1 = ax.bar(x - w / 2, c_acc, width=w, color=C_PERI, edgecolor="#6A7385", lw=0.6, label="Classic GPT-2 (123.6M)")
    b2 = ax.bar(x + w / 2, m_acc, width=w, color=C_BLUE, edgecolor=C_BLUE_DARK, lw=0.8, label="Modern-GPT (123.9M)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    # Highlight +5.5 and +6.3 deltas
    ax.annotate("+5.5%", xy=(0 + w / 2, m_acc[0] + 4.5), ha="center", fontsize=7.3, fontweight="bold", color=C_GREEN_DARK)
    ax.annotate("+6.3%", xy=(2 + w / 2, m_acc[2] + 4.5), ha="center", fontsize=7.3, fontweight="bold", color=C_GREEN_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks)
    ax.set_ylim(0, 68)
    ax.set_ylabel("子样本准确率 (%) ↑")
    ax.set_title("(b) 123M 架构消融：下游基准", fontweight="bold", pad=6)
    ax.grid(axis="y", color="#EAECEF", lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=7.1)

    # (c) 594M FP8 vs BF16 200-step stability probe
    ax = axes[2]
    steps = np.arange(1, len(st["bf16"]) + 1)
    bf16_l = [r["loss"] for r in st["bf16"]]
    fp8_l = [r["loss"] for r in st["fp8"]]
    ax.plot(steps, bf16_l, color=C_DARK, lw=1.5, ls="--", label="594M BF16 (16.6k tok/s)")
    ax.plot(steps, fp8_l, color=C_PEACH_DARK, lw=1.4, alpha=0.9, label="594M FP8 (20.1k tok/s, 1.21×)")
    ax.axvspan(181, 200, color=C_GREEN_LIGHT, alpha=0.55, label="末 20 步稳态验收窗")

    info = (
        "同初始化/同批次 200 步验收:\n"
        "• 提速比: 1.213× (> 1.2× 门槛)\n"
        "• 显存: 44.4 vs 59.7 GB (−25.6%)\n"
        "• |Δ末20步Loss|: 0.0187 (≤ 0.03)\n"
        "• 峰值梯度比: 1.246 (≤ 2.0)"
    )
    ax.text(
        0.97,
        0.66,
        info,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.0,
        bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": C_GREEN_DARK, "lw": 0.85},
    )
    ax.set_xlabel("对照训练步数 (每步 8,192 Tokens)")
    ax.set_ylabel("训练损失 (Loss ↓)")
    ax.set_title("(c) 594M FP8 vs BF16 数值稳定性", fontweight="bold", pad=6)
    ax.set_xlim(1, 202)
    ax.grid(color="#EAECEF", lw=0.6)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.9)

    save_fig(fig, "fig3_ablation_fp8")


# ==============================================================================
# Figure 4: 1:1 Replica of VAR Fig. 3 Bubble Pareto + Pretraining Trajectory
# ==============================================================================
def make_fig4() -> None:
    bm = load_json("outputs/benchmark_summary.json")["benchmarks"]
    fig = plt.figure(figsize=(13.2, 4.45))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.18, 1.0], wspace=0.25, hspace=0.18)

    # --- Panel (a) Left: VAR Fig. 3 style Bubble Scaling Pareto ---
    ax = fig.add_subplot(gs[:, 0])
    ax.set_facecolor(C_BG_VAR)
    ax.grid(color="white", lw=1.0, zorder=0)

    # Known public baseline pretraining token counts (billions) & param counts (millions)
    pub = [
        ("GPT-2 Medium\n(355M)", 40.0, bm["gpt2-medium"]["zh_bpb"], 355, C_PEACH_DARK, (48, 2.47)),
        ("GPT-2 Large\n(774M)", 40.0, bm["gpt2-large"]["zh_bpb"], 774, C_ROSE_DARK, (56, 2.26)),
        ("Pythia-410M\n(405M)", 300.0, bm["pythia-410m"]["zh_bpb"], 405, C_GREEN_DARK, (130, 1.56)),
        ("SmolLM-360M\n(362M)", 600.0, bm["SmolLM-360M"]["zh_bpb"], 362, C_LAV_DARK, (660, 1.82)),
        ("Qwen2.5-0.5B\n(494M, 18T)", 18000.0, bm["Qwen2.5-0.5B"]["zh_bpb"], 494, "#4C72B0", (4200, 1.09)),
    ]
    # Ours trajectory
    ours_t = [2.5, 5.0, 7.5, 10.114]
    ours_zh = [bm[k]["zh_bpb"] for k in ("2.5B", "5B", "7.5B", "Final")]
    ax.plot(ours_t, ours_zh, color=C_BLUE_DARK, lw=1.7, zorder=3)
    for t, y, sz in zip(ours_t, ours_zh, [75, 105, 135, 220]):
        ax.scatter(t, y, s=sz, color=C_BLUE_DARK, edgecolors="white", lw=0.9, zorder=4)

    for label, t, y, params, col, (tx, ty) in pub:
        ax.scatter(t, y, s=params * 0.38, color=col, alpha=0.88, edgecolors="white", lw=0.9, zorder=4)
        ax.text(tx, ty, label, fontsize=7.4, color=C_DARK, ha="left", va="center", zorder=5)

    # Signature VAR Fig. 3 yellow highlight box for Ours + lower-bound dashed reference
    ax.axhline(bm["Qwen2.5-0.5B"]["zh_bpb"], color="#555A64", ls="--", lw=0.9, zorder=2)
    ax.text(220, bm["Qwen2.5-0.5B"]["zh_bpb"] - 0.04, "Qwen2.5-0.5B 参考线 (0.954, 18T tokens)", fontsize=7.0, color="#4A4F59", va="top")

    ax.text(
        13.0,
        1.01,
        "Embodied-GPT (Ours)\n594M · 10.1B → ZH 1.004 / EN 0.852",
        fontsize=7.6,
        fontweight="bold",
        color=C_DARK,
        va="center",
        bbox={"boxstyle": "square,pad=0.25", "fc": C_CREAM, "ec": C_CREAM_DARK, "lw": 0.85},
        zorder=6,
    )
    ax.text(2.4, 1.24, "2.5B→7.5B", fontsize=7.0, color=C_BLUE_DARK)

    # Size legend in top-right (like VAR Fig. 3)
    for x_pos, s_val, s_lbl in [(1200, 360 * 0.38, "360M"), (3200, 594 * 0.38, "594M"), (9500, 774 * 0.38, "774M")]:
        ax.scatter(x_pos, 2.52, s=s_val, color="#8E939C", edgecolors="white", lw=0.7, zorder=4)
        ax.text(x_pos, 2.38, s_lbl, ha="center", va="top", fontsize=7.0, color="#4A4F59")
    ax.text(3200, 2.63, "参数量规模", ha="center", va="bottom", fontsize=7.2, color="#4A4F59")

    # Right spine "lower is better ↓" annotation (signature VAR Fig. 3)
    ax.annotate(
        "",
        xy=(1.025, 0.08),
        xytext=(1.025, 0.92),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": C_DARK, "lw": 1.0},
    )
    ax.text(1.055, 0.50, "越低越好 (lower is better)", transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=7.6)

    ax.set_xscale("log")
    ax.set_xlim(1.8, 32000)
    ax.set_xticks([2.5, 10, 40, 300, 1000, 18000])
    ax.set_xticklabels(["2.5B", "10B", "40B", "300B", "1T", "18T"])
    ax.set_ylim(0.79, 2.75)
    ax.set_xlabel("预训练语料规模 (Tokens，对数坐标)")
    ax.set_ylabel("中文验证集 Bits / Byte (ZH BPB ↓)")
    ax.set_title("(a) 公开基线与本模型的数据效率帕累托对比", fontweight="bold", pad=6)

    # --- Panel (b) Right Top: Pretraining BPB Trajectory ---
    ax_rt = fig.add_subplot(gs[0, 1])
    ckpts = ["2.5B", "5B", "7.5B", "Final", "Soup"]
    c_keys = ["2.5B", "5B", "7.5B", "Final", "Final-Soup"]
    cx = np.arange(len(ckpts))
    en_b = [bm[k]["en_bpb"] for k in c_keys]
    zh_b = [bm[k]["zh_bpb"] for k in c_keys]

    ax_rt.axvspan(2, 4, color=C_PEACH_LIGHT, alpha=0.45, label="Phase B 退火区间")
    ax_rt.plot(cx, en_b, color=C_BLUE_DARK, marker="o", ms=5.0, lw=1.8, label="EN BPB ↓")
    ax_rt.plot(cx, zh_b, color=C_PEACH_DARK, marker="s", ms=5.0, lw=1.8, label="ZH BPB ↓")
    for xi, e, z in zip(cx, en_b, zh_b):
        if xi in (0, 2, 3):
            ax_rt.text(xi, e - 0.032, f"{e:.3f}", ha="center", va="top", fontsize=7.1, color=C_BLUE_DARK)
            ax_rt.text(xi, z + 0.018, f"{z:.3f}", ha="center", va="bottom", fontsize=7.1, color=C_PEACH_DARK)
    ax_rt.set_ylim(0.79, 1.22)
    ax_rt.set_xticks(cx)
    ax_rt.tick_params(labelbottom=False)
    ax_rt.set_ylabel("Bits / Byte ↓")
    ax_rt.set_title("(b) 预训练轨迹与 Phase B 退火收益", fontweight="bold", pad=6)
    ax_rt.grid(color="#EAECEF", lw=0.6)
    ax_rt.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=7.0)

    # --- Panel (b) Right Bottom: General Accuracy & ARC-E Trajectory ---
    ax_rb = fig.add_subplot(gs[1, 1])
    acc_tasks = ["lambada_openai", "hellaswag", "piqa", "winogrande", "arc_easy", "arc_challenge", "mmlu", "ceval-valid", "cmmlu"]
    acc9 = [np.mean([bm[k][t] for t in acc_tasks]) * 100 for k in c_keys]
    arce = [bm[k]["arc_easy"] * 100 for k in c_keys]

    ax_rb.axvspan(2, 4, color=C_PEACH_LIGHT, alpha=0.45)
    ax_rb.plot(cx, acc9, color=C_BLUE_DARK, marker="o", ms=5.0, lw=1.8, label="9 项通用准确率均值 (%)")
    ax_rb.plot(cx, arce, color=C_GREEN_DARK, marker="^", ms=5.2, lw=1.8, label="ARC-Easy (%)")
    for xi, a9, ae in zip(cx, acc9, arce):
        if xi in (0, 2, 3):
            ax_rb.text(xi, a9 - 2.4, f"{a9:.1f}%", ha="center", va="top", fontsize=7.1, color=C_BLUE_DARK)
            ax_rb.text(xi, ae + 1.4, f"{ae:.1f}%", ha="center", va="bottom", fontsize=7.1, color=C_GREEN_DARK)
    ax_rb.annotate("+5.5% 退火跃升", xy=(3, arce[3]), xytext=(1.55, 55.0), fontsize=7.2, fontweight="bold", color=C_GREEN_DARK,
                   arrowprops={"arrowstyle": "->", "color": C_GREEN_DARK, "lw": 0.85})
    ax_rb.set_ylim(29.5, 62.5)
    ax_rb.set_xticks(cx)
    ax_rb.set_xticklabels(ckpts)
    ax_rb.set_xlabel("预训练检查点与尾部权重融合")
    ax_rb.set_ylabel("准确率 (%) ↑")
    ax_rb.grid(color="#EAECEF", lw=0.6)
    ax_rb.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.9)

    save_fig(fig, "fig4_scaling_pareto")


# ==============================================================================
# Figure 5: Post-Training 5-Stage Evolution & 500-Item Strict OOD Error Analysis
# ==============================================================================
def make_fig5() -> None:
    summary = load_json("outputs/benchmark_summary.json")
    bm = summary["benchmarks"]
    emb = summary["embodied"]
    acc_tasks = ["lambada_openai", "hellaswag", "piqa", "winogrande", "arc_easy", "arc_challenge", "mmlu", "ceval-valid", "cmmlu"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.15), gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.24})

    # (a) 5-stage grouped bar chart
    models = ["Final-Soup", "Chat-SFT", "Embodied-Full", "Embodied-LoRA", "Embodied-DPO"]
    labels = ["Final-Soup", "Chat-SFT", "Emb-Full", "Emb-LoRA\n(3.55% 参数)", "Emb-DPO\n(v4 最终)"]
    metrics_spec = [
        ("JSON 合法率", [emb[m]["metrics"]["json_valid"] * 100 for m in models], C_PERI, "#6A758C"),
        ("可执行率 (430题)", [emb[m]["metrics"]["executable"] * 100 for m in models], C_BLUE, C_BLUE_DARK),
        ("Step F1", [emb[m]["metrics"]["step_f1"] * 100 for m in models], C_GREEN, C_GREEN_DARK),
        ("拒答准确率 (70题)", [emb[m]["metrics"]["refusal_correct"] * 100 for m in models], C_ROSE, C_ROSE_DARK),
        ("9 项通用均值", [np.mean([bm[m][t] for t in acc_tasks]) * 100 for m in models], C_PEACH, C_PEACH_DARK),
    ]
    x = np.arange(len(models))
    bw = 0.165
    for idx_m, (name, vals, fc, ec) in enumerate(metrics_spec):
        offset = (idx_m - 2) * bw
        bars = ax1.bar(x + offset, vals, width=bw, color=fc, edgecolor=ec, lw=0.65, label=name, zorder=3)
        for j, bar in enumerate(bars):
            v = bar.get_height()
            if j >= 2 and idx_m in (1, 3):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.2,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    fontweight="bold" if j == 4 else "normal",
                    color=ec,
                )
            elif j == 4 and idx_m == 4:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, color=ec)

    ax1.axhline(np.mean([bm["Final-Soup"][t] for t in acc_tasks]) * 100, color=C_PEACH_DARK, ls=":", lw=0.95, zorder=2)
    ax1.text(0.05, 45.5, "通用能力基线 38.8%\n(全程零遗忘)", fontsize=7.0, color=C_PEACH_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0, 113)
    ax1.set_ylabel("得分 / 百分比 (%) ↑")
    ax1.set_title("(a) 后训练五阶段具身规划与通用能力保持", fontweight="bold", pad=6)
    ax1.grid(axis="y", color="#EAECEF", lw=0.6, zorder=0)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=7.0)

    # (b) Zoomed 500-item strict OOD error breakdown across the 3 Embodied models + v1 contrast
    # Pull v1 collapsed error counts directly from our verified benchmark log / backup or compare Full, LoRA, DPO v4
    e_models = ["Embodied-Full", "Embodied-LoRA", "Embodied-DPO"]
    e_labels = ["Embodied-Full\n(总错 130)", "Embodied-LoRA\n(总错 115)", "Embodied-DPO v4\n(总错 112 · 最优)"]
    cats = [
        ("missing_precondition_or_tool", "前置条件 / 工具缺失", C_BLUE),
        ("goal_not_met", "目标状态未完全满足", C_PEACH),
        ("closed_container", "未先打开封闭容器", C_LAV),
        ("single_hand_conflict", "单手夹爪冲突", C_CREAM),
        ("json_syntax", "JSON 语法错误", C_GRAY),
        ("hallucinated_object", "物体幻觉", C_ROSE),
        ("infeasible_task_executed", "危险执行不可行任务", C_RED),
    ]
    ex = np.arange(len(e_models))
    bottom = np.zeros(len(e_models))
    for key, cname, col in cats:
        vals = np.array([emb[m]["error_counts"].get(key, 0) for m in e_models])
        ax2.bar(ex, vals, width=0.52, bottom=bottom, color=col, edgecolor="#4A4F59", lw=0.55, label=cname, zorder=3)
        for i, v in enumerate(vals):
            if v >= 8:
                ax2.text(ex[i], bottom[i] + v / 2, str(int(v)), ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_DARK, zorder=4)
        bottom += vals

    for i, tot in enumerate(bottom):
        ax2.text(ex[i], tot + 2.2, f"合计 {int(tot)}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.annotate(
        "vs LoRA 关键消减:\n• 前置/工具缺失 55→39 (−29%)\n• 封闭容器违规 8→3 (−63%)\n• 幻觉=0 · 危险执行=0",
        xy=(2.0, 42),
        xytext=(-0.38, 152),
        fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": C_BLUE_DARK, "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": C_BLUE_DARK, "lw": 0.9, "connectionstyle": "arc3,rad=-0.16"},
    )
    ax2.set_xticks(ex)
    ax2.set_xticklabels(e_labels, fontsize=8.0)
    ax2.set_ylim(0, 195)
    ax2.set_ylabel("500 题严格 OOD 失败题数 ↓")
    ax2.set_title("(b) 具身规划失败精细归因（500 题 OOD 测试集）", fontweight="bold", pad=6)
    ax2.grid(axis="y", color="#EAECEF", lw=0.6, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.5)

    save_fig(fig, "fig5_posttrain_errors")


# ==============================================================================
# Figure 6: 1:1 Replica of NeurIPS 2025 Best Paper (Gated Attention) Fig. 3
# 3-panel DPO Collapse Diagnosis & Strong KL/NLL Anchoring Recovery
# ==============================================================================
def make_fig6() -> None:
    # Load real reference logps and DPO action bias
    ref = torch.load(ROOT / "checkpoints/posttrain/Embodied-DPO/reference.pt", map_location="cpu", weights_only=True)
    tr = ref["logps"]["train"].numpy()
    ref_good, ref_bad = tr[:, 0], tr[:, 1]

    c_act, r_act = Counter(), Counter()
    with (ROOT / "data/processed/dpo_embodied/train.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            with contextlib.suppress(json.JSONDecodeError, KeyError, TypeError):
                for s in json.loads(row["chosen"])["plan"]:
                    c_act[s["action"]] += 1
            with contextlib.suppress(json.JSONDecodeError, KeyError, TypeError):
                for s in json.loads(row["rejected"])["plan"]:
                    r_act[s["action"]] += 1

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85), gridspec_kw={"width_ratios": [1.05, 1.05, 1.05], "wspace": 0.28})

    # (a) Reference Log-Prob Distribution (exact ga_fig3 style: crisp slate-blue bins + red dashed median!)
    ax = axes[0]
    bins = np.linspace(-16, 0, 42)
    ax.hist(np.clip(ref_good, -16, 0), bins=bins, density=True, color=C_BLUE, edgecolor=C_DARK, lw=0.45, alpha=0.82, label="Chosen log π_ref(y_w)")
    ax.hist(np.clip(ref_bad, -16, 0), bins=bins, density=True, color=C_PEACH, edgecolor=C_PEACH_DARK, lw=0.45, alpha=0.52, label="Rejected log π_ref(y_l)")
    med_g = float(np.median(ref_good))
    med_b = float(np.median(ref_bad))
    ax.axvline(med_g, color=C_RED, ls="--", lw=1.25, label=f"Chosen 中位数 = {med_g:.2f}")
    ax.axvline(med_b, color="#555A64", ls=":", lw=1.15, label=f"Rejected 中位数 = {med_b:.2f}")
    ax.text(-15.5, 0.36, "69.7% 样本已满足\ny_w > y_l，上升空间\n仅约 +0.6 nats", fontsize=7.0,
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": C_RED, "lw": 0.75})
    ax.set_xlabel("参考模型整句总对数概率 (nats)")
    ax.set_ylabel("归一化概率密度")
    ax.set_title("(a) 概率天花板：LoRA 参考分布", fontweight="bold", pad=6)
    ax.grid(color="#EAECEF", lw=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.7)

    # (b) Action Count Bias (chosen - rejected)
    ax = axes[1]
    actions = ["place_on", "pick_up", "toggle_off", "clean", "open", "hand_over", "toggle_on", "close", "inspect", "slice"]
    diffs = [c_act[a] - r_act[a] for a in actions]
    y_pos = np.arange(len(actions))
    bar_cols = [C_RED if a == "place_on" else (C_PEACH if d < 0 else C_BLUE) for a, d in zip(actions, diffs)]
    ax.barh(y_pos, diffs, height=0.66, color=bar_cols, edgecolor="#4A4F59", lw=0.55, zorder=3)
    ax.axvline(0, color=C_DARK, lw=0.9, zorder=4)
    for yi, d in zip(y_pos, diffs):
        if d < 0:
            ax.text(d - 10, yi, f"{d:+d}", ha="right", va="center", fontsize=7.1, fontweight="bold" if d == -359 else "normal", color=C_RED if d == -359 else C_DARK)
        else:
            ax.text(d + 8, yi, f"{d:+d}", ha="left", va="center", fontsize=7.1, color=C_DARK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(actions, fontsize=7.6)
    ax.set_xlim(-455, 275)
    ax.set_xlabel("偏好对动作频次净差 (Chosen − Rejected)")
    ax.set_title("(b) 偏好数据动作偏置 (place_on = −359)", fontweight="bold", pad=6)
    ax.grid(axis="x", color="#EAECEF", lw=0.6, zorder=0)

    # (c) DPO v1 -> v2 -> v3 -> v4 Trust-Region Recovery Curve
    ax = axes[2]
    vers = ["v1\nβ=0.1\nλ=0.1", "v2\nβ=0.05\nλ=2.0", "v3\nβ=0.5\nλ=1.0", "v4 (最终)\nβ=1.0\nλ=10.0"]
    vx = np.arange(len(vers))
    kl_delta = [59.2, 37.8, 7.5, 3.2]  # Δ = val_reward_margin / β (nats)
    exec_val60 = [21.2, 54.0, 72.0, 82.0]  # v1 is test500 (collapsed), v2-v4 on val_60

    ax_r = ax.twinx()
    bars = ax_r.bar(vx, kl_delta, width=0.45, color=C_PEACH_LIGHT, edgecolor=C_PEACH_DARK, lw=0.8, alpha=0.75, label="KL 偏移 Δ = margin/β (nats)", zorder=1)
    for idx_b, (b, d) in enumerate(zip(bars, kl_delta)):
        y_txt = d - 5.5 if idx_b == 1 else d + 1.8
        ax_r.text(b.get_x() + b.get_width() / 2, y_txt, f"{d:.1f}", ha="center", va="bottom", fontsize=7.0, color=C_PEACH_DARK, fontweight="bold")

    ax.plot(vx, exec_val60, color=C_BLUE_DARK, marker="o", ms=5.8, lw=2.0, label="具身可执行率 (val60 / v1:test500)", zorder=5)
    ax.scatter([3], [74.19], marker="*", s=125, color=C_GREEN_DARK, edgecolor="white", lw=0.6, zorder=6, label="v4 500 题 OOD 实测 (74.19% 最优)")
    ax.axhline(73.72, color=C_GREEN_DARK, ls="--", lw=1.0, zorder=3, label="LoRA 500 题 OOD 基线 (73.72%)")
    for idx_e, (xi, e) in enumerate(zip(vx, exec_val60)):
        dy = 4.2 if idx_e != 1 else 5.2
        ax.text(xi, e + dy, f"{e:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE_DARK, zorder=6)

    ax.set_xticks(vx)
    ax.set_xticklabels(vers, fontsize=7.4)
    ax.set_ylim(0, 122)
    ax_r.set_ylim(0, 92)
    ax.set_ylabel("可执行率 (%) ↑", color=C_BLUE_DARK)
    ax_r.set_ylabel("对数概率偏移 Δ (nats) ↓", color=C_PEACH_DARK)
    ax.set_title("(c) 强 KL/NLL 锚定调优与信任域收敛", fontweight="bold", pad=6)
    ax.grid(axis="y", color="#EAECEF", lw=0.6, zorder=0)
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)

    # Combined clean legend in top whitespace
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=1, frameon=True, facecolor="white", edgecolor="#D0D4DC", fontsize=6.1, bbox_to_anchor=(0.50, 0.99))

    save_fig(fig, "fig6_dpo_diagnosis")


def main() -> None:
    setup_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()


if __name__ == "__main__":
    main()
