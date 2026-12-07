"""Combine measured artifacts into the course report and machine-readable results."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from scripts.run_all_benchmarks import MODELS, POST, TASKS
from src.eval.eval_embodied import ERRORS

TRAJECTORY = ["2.5B", "5B", "7.5B", "Final", "Final-Soup"]
TITLE = [
    "EN BPB ↓",
    "ZH BPB ↓",
    "WikiText-2 PPL ↓",
    "LAMBADA",
    "HellaSwag",
    "PIQA",
    "WinoGrande",
    "ARC-E",
    "ARC-C",
    "MMLU (5)",
    "C-Eval (5)",
    "CMMLU (5)",
]
EMB = ["json_valid", "executable", "step_f1", "refusal_correct"]
PENDING = "待测"


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def read_log(path):
    if not path.exists():
        return []
    output = []
    with path.open() as stream:
        for line in stream:
            try:
                output.append(json.loads(line))
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                break  # A writer is appending the last line.
    return output


def config(path):
    return yaml.safe_load(path.read_text()) if path.is_file() else {}


def elapsed_hours(directory):
    from tensorboard.backend.event_processing.event_file_loader import (
        LegacyEventFileLoader,
    )

    first = last = None
    for path in sorted(directory.glob("events.out.tfevents.*")):
        for event in LegacyEventFileLoader(str(path)).Load():
            first = event.wall_time if first is None else min(first, event.wall_time)
            last = event.wall_time if last is None else max(last, event.wall_time)
    return (last - first) / 3600 if first is not None else None


def collect(root):
    output = root / "outputs"
    benchmark = output / "benchmarks"
    matrix = {}
    for model in MODELS:
        matrix[model] = {}
        for task in TASKS:
            cell = load(benchmark / model / f"{task}.json")
            value = cell.get("value")
            if cell and (
                cell.get("model") != model
                or cell.get("task") != task
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid benchmark cell for {model}/{task}")
            matrix[model][task] = value
    embodied = {m: load(benchmark / m / "embodied.json") for m in ["Final-Soup", *POST]}
    training = {}
    for model in POST:
        steps = read_log(root / "checkpoints/posttrain" / model / "metrics.jsonl")
        if steps:
            training[model] = {
                "trainable_parameters": steps[-1].get("trainable_parameters"),
                "trainable_fraction": steps[-1].get("trainable_fraction"),
                "step_hours": sum(r["step_seconds"] for r in steps) / 3600,
                "peak_GB": max(r.get("peak_memory_bytes", 0) for r in steps) / 1e9,
            }
    train_log = [
        r
        for r in read_log(output / "logs/pretrain_main.jsonl")
        if r["event"] == "train"
    ]
    last = train_log[-1] if train_log else {}
    spec = load(output / "model_parameters.json").get("model_main_600m", {})
    run = config(root / "configs/pretrain_main.yaml")
    compression = load(output / "tokenizer_metrics.json")
    specs = {
        **spec,
        **config(root / "configs/model_main_600m.yaml"),
        "precision": run.get("precision"),
        "target_tokens": run.get("target_tokens"),
        "tokens_seen": last.get("tokens_seen"),
        "phase": last.get("phase"),
        "elapsed_hours": elapsed_hours(output / "tb/pretrain"),
        "rolling_tokens_s": next(
            (
                r["rolling_tokens_s"]
                for r in reversed(train_log)
                if r.get("rolling_tokens_s") is not None
            ),
            None,
        ),
        "step_hours": sum(r["seconds"] for r in train_log) / 3600
        if train_log
        else None,
        "bytes_per_token": {
            lang: compression.get(lang, {}).get("bytes_per_token")
            for lang in ("en", "zh")
        },
    }
    if specs["tokens_seen"] and specs.get("non_embedding"):
        specs["tokens_per_non_embedding_parameter"] = (
            specs["tokens_seen"] / specs["non_embedding"]
        )
    return {
        "benchmarks": matrix,
        "embodied": embodied,
        "posttraining": training,
        "specifications": specs,
        "ablation": load(output / "ablation.json"),
        "inference": load(output / "inference_bench.json"),
        "soup": load(output / "model_soup.json"),
        "chat_cases": load(output / "chat_cases.json"),
    }


def fmt(value):
    if value is None:
        return PENDING
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(fmt(v) for v in row) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )


def accuracy(row):
    scores = [row[k] for k in TASKS[3:]]
    return mean(scores) if all(v is not None for v in scores) else None


def difference(a, b):
    return a - b if a is not None and b is not None else None


def generate_report(root):
    root = Path(root)
    data = collect(root)
    specs = data["specifications"]
    matrix = data["benchmarks"]
    done = sum(v is not None for model in matrix.values() for v in model.values())
    paragraphs = [
        "# Embodied-GPT 实验报告",
        f"通用评测已完成 {done} / {len(MODELS) * len(TASKS)} 个单元格。待测表示尚无对应实测产物。",
        "## 1. 主模型参数与预训练实测",
        table(
            ["指标", "实测值"],
            [
                ["参数总量", specs.get("total")],
                ["非嵌入参数", specs.get("non_embedding")],
                *[
                    [name + " 参数占比（%）", v]
                    for name, v in specs.get("percent", {}).items()
                ],
                ["上下文长度", specs.get("max_seq_len")],
                ["词表大小", specs.get("vocab_size")],
                ["训练精度", specs["precision"]],
                ["当前阶段", specs["phase"]],
                ["已训练 tokens", specs["tokens_seen"]],
                ["目标 tokens", specs["target_tokens"]],
                [
                    "D / N_non_emb（已训练）",
                    specs.get("tokens_per_non_embedding_parameter"),
                ],
                ["最近滚动吞吐（tokens/s）", specs["rolling_tokens_s"]],
                ["累计训练步耗时（小时）", specs["step_hours"]],
                ["TensorBoard 首末事件墙钟耗时（小时）", specs["elapsed_hours"]],
                *[
                    [lang.upper() + " bytes/token", v]
                    for lang, v in specs["bytes_per_token"].items()
                ],
            ],
        ),
        "## 2. 同数据架构消融",
    ]
    ablations = []
    for arch in ("classic_gpt2", "modern_gpt"):
        run = data["ablation"].get("models", {}).get(arch, {})
        val = (run.get("validation") or [{}])[-1]
        ablations.append(
            [
                arch,
                run.get("tokens"),
                run.get("train_tokens_s"),
                *(val.get(lang, {}).get("bpb") for lang in ("en", "zh")),
                *(
                    run.get("benchmarks", {}).get(k, {}).get("acc,none")
                    for k in (
                        "hellaswag",
                        "piqa",
                        "arc_easy",
                        "ceval-valid_computer_architecture",
                    )
                ),
            ]
        )
    paragraphs.extend(
        [
            table(
                [
                    "架构",
                    "tokens",
                    "tokens/s",
                    "EN BPB",
                    "ZH BPB",
                    "HellaSwag",
                    "PIQA",
                    "ARC-E",
                    "C-Eval 计算机体系结构",
                ],
                ablations,
            ),
            "消融评测沿用 ablation.json 中有限子样本的原始 acc。全量评测表的 HellaSwag、PIQA、ARC-E 和 ARC-C 使用 acc_norm。",
            "## 3. 预训练轨迹、公开基线与后训练通用基准",
            table(["模型", *TITLE], [[m, *matrix[m].values()] for m in MODELS]),
            "## 4. 后训练演进与通用能力保持",
        ]
    )
    comparison = []
    base = accuracy(matrix["Final-Soup"])
    for model in ["Final-Soup", *POST]:
        train = data["posttraining"].get(model, {})
        metrics = data["embodied"][model].get("metrics", {})
        avg = accuracy(matrix[model])
        comparison.append(
            [
                model,
                train.get("trainable_parameters"),
                train.get("trainable_fraction"),
                train.get("peak_GB"),
                train.get("step_hours"),
                *(metrics.get(k) for k in EMB),
                avg,
                difference(avg, base),
            ]
        )
    paragraphs.extend(
        [
            table(
                [
                    "模型",
                    "可训练参数",
                    "可训练比例",
                    "峰值 GB",
                    "训练步小时",
                    "JSON 合法率",
                    "可执行率",
                    "Step F1",
                    "拒答准确率",
                    "9 项准确率平均",
                    "较 Soup 变化",
                ],
                comparison,
            ),
            "## 5. 推理性能与定性输出",
        ]
    )
    inf = data["inference"]
    speed_rows = []
    for mode in ("uncached", "cached"):
        speed = inf.get("speed", {}).get(mode, {})
        speed_rows.append(
            [
                mode,
                inf.get("device"),
                inf.get("checkpoint"),
                *(
                    speed.get(k)
                    for k in ("prefill_tokens_s", "decode_tokens_s", "peak_vram_bytes")
                ),
            ]
        )
    paragraphs.append(
        table(
            [
                "KV cache",
                "设备",
                "权重",
                "Prefill tokens/s",
                "Decode tokens/s",
                "峰值显存 bytes",
            ],
            speed_rows,
        )
    )
    chat = data["chat_cases"]
    cases = chat if isinstance(chat, list) else chat.get("cases", [])
    for model, obj in data["embodied"].items():
        samples = obj.get("cases", [])
        if isinstance(samples, dict):
            samples = [
                case
                for group in samples.values()
                for case in (group if isinstance(group, list) else [group])
            ]
        cases = [
            *cases,
            *(dict(case, model=model) for case in samples if isinstance(case, dict)),
        ]
    paragraphs.append("### 通用对话与具身规划示例")
    if cases:
        for sample in cases:
            paragraphs.append(
                "```json\n" + json.dumps(sample, ensure_ascii=False, indent=2) + "\n```"
            )
    else:
        paragraphs.append(PENDING)
    paragraphs.extend(
        [
            "## 补充实验",
            "### RoPE 长度外推",
            table(
                ["上下文", "EN PPL", "ZH PPL"],
                [
                    [
                        n,
                        *(
                            inf.get("rope", {}).get(n, {}).get(l, {}).get("ppl")
                            for l in ("en", "zh")
                        ),
                    ]
                    for n in ("2048", "4096")
                ],
            ),
            "### 退火与 Soup 变化",
        ]
    )
    paragraphs.append(
        table(
            ["指标", "7.5B", "Final", "Final-Soup", "Final − 7.5B", "Soup − Final"],
            [
                [
                    title,
                    matrix["7.5B"][k],
                    matrix["Final"][k],
                    matrix["Final-Soup"][k],
                    difference(matrix["Final"][k], matrix["7.5B"][k]),
                    difference(matrix["Final-Soup"][k], matrix["Final"][k]),
                ]
                for k, title in zip(TASKS, TITLE, strict=True)
            ],
        )
    )
    soup = data["soup"]
    if soup.get("comparisons"):
        paragraphs.append(
            table(
                ["Soup 权重", "EN BPB", "ZH BPB", "均值"],
                [
                    [r["weights"], r["en_bpb"], r["zh_bpb"], r["mean_bpb"]]
                    for r in soup["comparisons"]
                ],
            )
        )
    paragraphs.append("### 具身失败归因（题数）")
    categories = ERRORS
    paragraphs.append(
        table(
            ["模型", "题数", *categories],
            [
                [
                    model,
                    obj.get("count"),
                    *(
                        obj.get("error_counts", {}).get(k, 0) if obj else None
                        for k in categories
                    ),
                ]
                for model, obj in data["embodied"].items()
            ],
        )
    )
    output = root / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    for name, content in [
        ("FINAL_METRICS_REPORT.md", "\n\n".join(paragraphs)),
        (
            "benchmark_summary.json",
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
        ),
    ]:
        tmp = output / (name + ".tmp")
        tmp.write_text(content + "\n")
        tmp.replace(output / name)
    return data


def sample_chat_cases(root, checkpoint, device):
    from src.inference.generate import (
        chat_prompt,
        load_model,
        load_tokenizer,
        stream_text,
    )

    model = load_model(checkpoint, device)
    tok = load_tokenizer(root / "checkpoints/tokenizer", model)
    cases = []
    for language, instruction in [
        ("en", "Why does a wet towel dry faster when it is spread out?"),
        ("zh", "为什么把湿毛巾摊开后，它会干得更快？"),
    ]:
        prompt = chat_prompt([{"role": "user", "content": instruction}])
        output = "".join(
            stream_text(model, tok, prompt, max_new_tokens=160, temperature=0.0)
        )
        cases.append(
            {
                "checkpoint": str(checkpoint),
                "language": language,
                "instruction": instruction,
                "output": output,
            }
        )
    dest = root / "outputs/chat_cases.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--sample-chat-checkpoint",
        type=Path,
        help="Generate two deterministic bilingual QA examples for the report",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.sample_chat_checkpoint:
        sample_chat_cases(args.root, args.sample_chat_checkpoint, args.device)
    generate_report(args.root)
