"""Resume full offline language and embodied evaluations one verified result at a time."""

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import numpy as np

PUBLIC = {
    "gpt2-medium": "openai-community/gpt2-medium",
    "pythia-410m": "EleutherAI/pythia-410m",
    "SmolLM-360M": "HuggingFaceTB/SmolLM-360M",
    "gpt2-large": "openai-community/gpt2-large",
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B",
}
POST = ("Chat-SFT", "Embodied-Full", "Embodied-LoRA", "Embodied-DPO")
MODELS = (*PUBLIC, "2.5B", "5B", "7.5B", "Final", "Final-Soup", *POST)
TASKS = (
    "en_bpb",
    "zh_bpb",
    "wikitext",
    "lambada_openai",
    "hellaswag",
    "piqa",
    "winogrande",
    "arc_easy",
    "arc_challenge",
    "mmlu",
    "ceval-valid",
    "cmmlu",
)
DATASET_REPOS = {
    "wikitext": "EleutherAI/wikitext_document_level",
    "lambada_openai": "EleutherAI/lambada_openai",
    "hellaswag": "Rowan/hellaswag",
    "piqa": "baber/piqa",
    "winogrande": "allenai/winogrande",
    "arc_easy": "allenai/ai2_arc",
    "arc_challenge": "allenai/ai2_arc",
    "mmlu": "cais/mmlu",
    "ceval-valid": "ceval/ceval-exam",
    "cmmlu": "haonan-li/cmmlu",
}
FIVE_SHOT = {"mmlu", "ceval-valid", "cmmlu"}
TOKENIZER = Path("checkpoints/tokenizer")
DATA = Path("data/processed")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bpb(lm, directory, tokenizer, signature):
    """Each model tokenizes identical complete documents, preserving all whitespace."""
    from lm_eval.api.instance import Instance

    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["tokenizer"] != signature:
        raise ValueError("Validation tokenizer SHA mismatch")
    requests = []
    total_bytes = count = 0
    total_nll = 0.0
    for shard in manifest["shards"]:
        ids = np.memmap(directory / shard["file"], mode="r", dtype="<u2")
        ends = np.flatnonzero(ids == 0)
        if (
            len(ids) != shard["tokens"]
            or len(ends) != shard["documents"]
            or not len(ends)
            or ends[-1] != len(ids) - 1
        ):
            raise ValueError("Incomplete validation shard or invalid EOS boundaries")
        start = byte_count = 0
        for end in ends:
            text = tokenizer.decode(ids[start:end].tolist(), skip_special_tokens=False)
            start = end + 1
            byte_count += len(text.encode("utf-8"))
            requests.append(Instance("loglikelihood_rolling", {}, (text,), count))
            count += 1
            if len(requests) == 64:
                total_nll -= math.fsum(lm.loglikelihood_rolling(requests))
                requests.clear()
        if byte_count != shard["bytes"]:
            raise ValueError("Decoded UTF-8 size differs from source manifest")
        total_bytes += byte_count
    if requests:
        total_nll -= math.fsum(lm.loglikelihood_rolling(requests))
    if not math.isfinite(total_nll) or total_nll < 0 or total_bytes <= 0:
        raise ValueError("Invalid validation likelihood or byte count")
    return {
        "value": total_nll / total_bytes / math.log(2),
        "total_nll": total_nll,
        "bytes": total_bytes,
        "documents": count,
    }


def metric(task, result):
    groups = result.get("groups") or {}
    row = groups[task] if task in groups else result["results"][task]
    key = "word_perplexity,none" if task == "wikitext" else "acc,none"
    if task in {"hellaswag", "piqa", "arc_easy", "arc_challenge"}:
        key = "acc_norm,none"
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key} for {task}")
    return value


def completed(cell, signature):
    return cell.get("signature") == signature and math.isfinite(
        cell.get("value", math.nan)
    )


def native_checkpoint(name):
    if name in POST:
        return Path("checkpoints/posttrain") / name / "final.pt"
    if name == "Final-Soup":
        return Path(json.loads(Path("outputs/model_soup.json").read_text())["selected"])
    return Path("checkpoints/pretrain/snapshots") / (
        ("final" if name == "Final" else name) + ".pt"
    )


def load_lm(name, path, args, model_signature):
    from lm_eval.models.huggingface import HFLM

    from src.eval.hf_wrapper import export_native

    if name not in PUBLIC:
        export = Path("checkpoints/eval-hf") / name / model_signature
        ready = export / ".ready"
        if not ready.exists():
            export_native(path, export, TOKENIZER)
            ready.touch()
        path = export

    class BenchmarkLM(HFLM):
        @cached_property
        def max_context_batch_size(self):
            return super()._detect_batch_size()

        def _detect_batch_size(self, requests=None, pos=0):
            # Each rolling BPB chunk probes the same model at its maximum context.
            if requests is None:
                return self.max_context_batch_size
            return super()._detect_batch_size(requests, pos)

    return BenchmarkLM(
        pretrained=str(path),
        backend="causal",
        batch_size=args.batch_size,
        device=args.device,
        dtype="bfloat16" if args.device == "cuda" else "float32",
    )


def harness_result(manager, lm, task, shots, limit=None):
    from lm_eval.evaluator import evaluate

    loaded = manager.load([task])
    for leaf in loaded["tasks"].values():
        leaf.set_config(key="num_fewshot", value=shots)
        leaf.set_fewshot_seed(seed=601)
    raw = evaluate(
        lm=lm, task_dict=loaded, log_samples=False, bootstrap_iters=0, limit=limit
    )
    return {
        "value": metric(task, raw),
        "n_samples": raw["n-samples"],
        "results": raw["results"],
        "groups": raw.get("groups", {}),
    }


def run(args):
    from huggingface_hub import snapshot_download
    from lm_eval.tasks import TaskManager
    from tokenizers import Tokenizer

    from src.data.download_pretrain import write_json

    manager = TaskManager()
    tokenizer_file = TOKENIZER / "tokenizer.json"
    tokenizer_sig = sha(tokenizer_file)
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    code = sha(Path(__file__))
    cache_report = Path("outputs/cache_status.json")
    revisions = (
        json.loads(cache_report.read_text())["dataset_revisions"]
        if cache_report.is_file()
        else {}
    )
    for name in args.models:
        if name in PUBLIC:
            path = Path(snapshot_download(PUBLIC[name], local_files_only=True))
            model_id = path.name
        else:
            path = native_checkpoint(name)
            model_id = sha(path)
        out = args.output / name
        out.mkdir(parents=True, exist_ok=True)
        lm = None
        try:
            for task in args.tasks:
                shots = 5 if task in FIVE_SHOT else 0
                sig = [
                    code,
                    model_id,
                    task,
                    shots,
                    args.device,
                    tokenizer_sig,
                    version("lm_eval"),
                ]
                validation = DATA / f"val_{task[:2]}"
                if task.endswith("_bpb"):
                    sig.append(sha(validation / "manifest.json"))
                else:
                    sig.append(revisions.get(DATASET_REPOS[task]))
                cell = out / f"{task}.json"
                if cell.exists() and completed(json.loads(cell.read_text()), sig):
                    continue
                if lm is None:
                    lm = load_lm(name, path, args, model_id)
                print(f"Evaluating {name} {task} ({shots}-shot)", flush=True)
                if task.endswith("_bpb"):
                    result = bpb(lm, validation, tokenizer, tokenizer_sig)
                else:
                    result = harness_result(manager, lm, task, shots)
                write_json(
                    cell,
                    dict(model=name, task=task, shots=shots, signature=sig, **result),
                )
        finally:
            del lm
            gc.collect()
        if name not in ("Final-Soup", *POST) or args.skip_embodied:
            continue
        data = DATA / "sft_embodied/test_500.jsonl"
        sig = [
            model_id,
            sha(data),
            sha(Path("src/eval/eval_embodied.py")),
            tokenizer_sig,
            sha(Path("src/inference/generate.py")),
            args.device,
        ]
        dest = out / "embodied.json"
        if dest.exists() and json.loads(dest.read_text()).get("signature") == sig:
            continue
        temp = dest.with_suffix(".working.json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.eval.eval_embodied",
                "--checkpoint",
                str(path),
                "--device",
                args.device,
                "--data",
                str(data),
                "--output",
                str(temp),
            ],
            check=True,
        )
        report = json.loads(temp.read_text())
        if report["count"] != 500 or not all(
            math.isfinite(v) for v in report["metrics"].values()
        ):
            raise ValueError(f"Incomplete embodied report: {name}")
        write_json(dest, dict(signature=sig, **report))
        temp.unlink()


def parse_args(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument(
        "--batch-size",
        help="Positive integer or auto (default: auto on CUDA, 1 on CPU)",
    )
    cli.add_argument("--output", type=Path, default=Path("outputs/benchmarks"))
    cli.add_argument("--skip-embodied", action="store_true")
    args = cli.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = "auto" if args.device == "cuda" else "1"
    elif args.batch_size != "auto" and not (
        args.batch_size.isdecimal() and int(args.batch_size) > 0
    ):
        cli.error("--batch-size must be auto or a positive integer")
    return args


def main():
    args = parse_args()
    cache = Path("data/raw/hf-eval-cache").resolve()
    os.environ.update(
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
