"""Pin and verify the local model and lm-eval dataset caches using public HF digests."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = [
    "openai-community/gpt2-medium",
    "EleutherAI/pythia-410m",
    "HuggingFaceTB/SmolLM-360M",
    "openai-community/gpt2-large",
    "Qwen/Qwen2.5-0.5B",
]
TASKS = [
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
]
DATASETS = {
    "EleutherAI/wikitext_document_level": ["wikitext-2-raw-v1"],
    "EleutherAI/lambada_openai": ["default"],
    "Rowan/hellaswag": ["default"],
    "baber/piqa": ["default"],
    "allenai/winogrande": ["winogrande_xl"],
    "allenai/ai2_arc": ["ARC-Easy", "ARC-Challenge"],
    "cais/mmlu": [],
    "ceval/ceval-exam": [],
    "haonan-li/cmmlu": [],
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def metadata(root, kind, repo, *, offline=False):
    path = root / "revisions" / kind / (repo.replace("/", "--") + ".json")
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        content = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--retry-all-errors",
                "--max-time",
                "45",
                f"https://huggingface.co/api/{kind}/{repo}?blobs=true",
            ]
        )
        data = json.loads(content)
        if len(data["sha"]) != 40 or not data["siblings"]:
            raise ValueError(f"Incomplete metadata: {repo}")
        save(path, data)
    return json.loads(path.read_text())


def verified_file(root, kind, repo, rev, item):
    name, size = item["rfilename"], item["size"]
    oid = item.get("lfs", {}).get("sha256") or item["blobId"]
    cache = root / "hub" / (kind + "--" + repo.replace("/", "--"))
    dest = cache / "snapshots" / rev / name
    blob = cache / "blobs" / oid
    if not blob.exists():
        blob.parent.mkdir(parents=True, exist_ok=True)
        tmp = blob.with_suffix(".part")
        hf_prefix = "datasets/" if kind == "datasets" else ""
        sources = [
            f"https://modelscope.cn/{kind}/{repo}/resolve/master/{name}",
            f"https://huggingface.co/{hf_prefix}{repo}/resolve/{rev}/{name}",
        ]
        if repo == "ceval/ceval-exam":
            # The ModelScope repository has a different layout and returns 404 for these shards.
            subject, filename = name.split("/")
            split = filename.split("-")[0]
            sources = [
                f"https://hf-mirror.com/datasets/{repo}/resolve/{rev}/{name}",
                f"https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{subject}/{split}/0000.parquet",
                sources[1],
            ]
        for url in sources:
            result = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "10",
                    "--speed-time",
                    "20",
                    "--speed-limit",
                    "4096",
                    "--retry",
                    "2",
                    "--retry-delay",
                    "1",
                    "-C",
                    "-",
                    "-o",
                    str(tmp),
                    url,
                ],
                check=False,
            )
            if result.returncode or not tmp.exists() or tmp.stat().st_size != size:
                if tmp.exists() and tmp.stat().st_size >= size:
                    tmp.unlink()
                continue
            digest = (
                hashlib.sha256()
                if len(oid) == 64
                else hashlib.sha1(f"blob {size}\0".encode())
            )
            with tmp.open("rb") as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != oid:
                tmp.unlink()
                continue
            tmp.replace(blob)
            break
        else:
            raise OSError(f"Could not retrieve and verify {repo}/{name}")
    if blob.stat().st_size != size:
        raise ValueError(f"Corrupt cached blob {blob}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(os.path.relpath(blob, dest.parent))
    return dest


def fetch(root, kind, repo, select):
    data = metadata(root, kind, repo)
    rev = data["sha"]
    files = [x for x in data["siblings"] if select(x["rfilename"])]
    if not files:
        raise ValueError(f"No files selected from {repo}")
    for item in files:
        verified_file(root, kind, repo, rev, item)
    repo_root = root / "hub" / (kind + "--" + repo.replace("/", "--"))
    ref = repo_root / "refs/main"
    ref.parent.mkdir(exist_ok=True)
    ref.write_text(rev)
    print(f"Cached {repo}@{rev} ({len(files)} files)", flush=True)
    return repo_root / "snapshots" / rev


def fetch_model(root, repo):
    return fetch(
        root,
        "models",
        repo,
        lambda n: (
            "/" not in n
            and (
                n
                in {
                    "config.json",
                    "generation_config.json",
                    "merges.txt",
                    "vocab.json",
                    "special_tokens_map.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "model.safetensors.index.json",
                }
                or n.endswith(".safetensors")
            )
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("data/raw/hf-eval-cache"))
    cli.add_argument("--output", type=Path, default=Path("outputs/cache_status.json"))
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    cli.add_argument(
        "--stage", choices=("all", "models", "datasets", "verify"), default="all"
    )
    cli.add_argument(
        "--dataset",
        action="append",
        choices=list(DATASETS),
        help="Restrict the dataset preparation stage",
    )
    args = cli.parse_args()
    root = args.cache.resolve()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HOME=str(root),
        HF_HUB_CACHE=str(root / "hub"),
        HF_DATASETS_CACHE=str(root / "datasets"),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    if args.stage in ("models", "all"):
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(lambda repo: fetch_model(root, repo), MODELS))
    if args.stage in ("datasets", "all"):
        prepare_datasets(root, args.workers, args.dataset or DATASETS)
    if args.stage == "all":
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--stage",
                "verify",
                "--cache",
                str(root),
                "--output",
                str(args.output),
            ],
            check=True,
        )
    elif args.stage == "verify":
        os.environ.update(
            HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
        )
        verify(root, args.output)


def install_splits(root, repo, config, rev, tables):
    """Write datasets' documented Arrow + DatasetInfo cache layout for offline load_dataset."""
    import tempfile

    import pyarrow as pa
    from datasets import Dataset, DatasetInfo, SplitDict, SplitInfo, Version
    from datasets.naming import camelcase_to_snakecase

    org, slug = repo.split("/")
    name = camelcase_to_snakecase(slug)
    directory = root / "datasets" / f"{org}___{name}" / config / "0.0.0" / rev
    if (directory / "dataset_info.json").is_file():
        return
    directory.parent.mkdir(parents=True, exist_ok=True)
    splits = SplitDict()
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp) / rev
        stage.mkdir()
        for split, table in tables.items():
            ds = Dataset(table)
            with (
                pa.OSFile(str(stage / f"{name}-{split}.arrow"), "wb") as sink,
                pa.ipc.new_stream(sink, ds.data.schema) as stream,
            ):
                stream.write_table(ds.data.table)
            splits.add(
                SplitInfo(
                    name=split,
                    num_examples=len(ds),
                    num_bytes=ds.data.nbytes,
                    dataset_name=name,
                )
            )
        info = DatasetInfo(
            dataset_name=name,
            config_name=config,
            builder_name="parquet",
            version=Version("0.0.0"),
            features=ds.features,
            splits=splits,
        )
        info.write_to_directory(str(stage))
        stage.rename(directory)


def dataset_files(repo, name):
    parts = name.split("/")
    if repo == "haonan-li/cmmlu":
        return name == "cmmlu_v1_0_1.zip"
    if not name.endswith(".parquet"):
        return False
    if repo == "cais/mmlu":
        return parts[0] == "all" and not parts[-1].startswith("auxiliary")
    if repo == "ceval/ceval-exam":
        return True
    if repo in {"Rowan/hellaswag", "baber/piqa"}:
        return True
    return parts[0] in DATASETS[repo]


def prepare_datasets(root, workers, repos):
    import re
    from collections import defaultdict
    from zipfile import ZipFile

    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for repo in repos:
        data = metadata(root, "datasets", repo)
        rev = data["sha"]
        files = [f for f in data["siblings"] if dataset_files(repo, f["rfilename"])]
        if not files:
            raise ValueError(f"No benchmark splits found in {repo}")
        with ThreadPoolExecutor(workers) as pool:
            paths = list(
                pool.map(
                    lambda f, repo=repo, rev=rev: verified_file(
                        root, "datasets", repo, rev, f
                    ),
                    files,
                )
            )
        configs = defaultdict(dict)
        if repo == "haonan-li/cmmlu":
            with ZipFile(paths[0]) as archive:
                for entry in archive.namelist():
                    parts = Path(entry).parts
                    if (
                        len(parts) >= 2
                        and parts[-2] in {"dev", "test"}
                        and entry.endswith(".csv")
                    ):
                        with archive.open(entry) as source:
                            frame = pd.read_csv(
                                source, keep_default_na=False, dtype=str
                            )
                        configs[Path(entry).stem][parts[-2]] = pa.Table.from_pandas(
                            frame, preserve_index=False
                        )
        else:
            for path, item in zip(paths, files, strict=True):
                name = item["rfilename"]
                hits = re.findall(
                    r"(?:^|[/_-])(validation|train|test|dev|val)(?:[./_-]|$)", name
                )
                if not hits:
                    raise ValueError(f"Unknown split {repo}/{name}")
                split = hits[0]
                table = pq.read_table(path, use_threads=False)
                if repo == "cais/mmlu":
                    for subject in pc.unique(table["subject"]).to_pylist():
                        configs[subject][split] = table.filter(
                            pc.equal(table["subject"], subject)
                        )
                else:
                    config = (
                        "default"
                        if repo in {"Rowan/hellaswag", "baber/piqa"}
                        else name.split("/")[0]
                    )
                    configs[config][split] = table
        for config, tables in configs.items():
            cache_hash = rev
            if repo == "haonan-li/cmmlu":
                cache_hash += "-csv-strings"
            if repo == "ceval/ceval-exam":
                # Some published shards use int64 IDs; the pinned card specifies int32.
                entry = next(
                    info
                    for info in data["cardData"]["dataset_info"]
                    if info["config_name"] == config
                )
                schema = pa.schema(
                    [
                        (f["name"], pa.type_for_alias(f["dtype"]))
                        for f in entry["features"]
                    ]
                )
                tables = {
                    split: table.cast(schema, safe=True)
                    for split, table in tables.items()
                }
                cache_hash += "-card-schema"
            install_splits(root, repo, config, cache_hash, tables)
        print(f"Prepared {repo}@{rev}: {len(configs)} configs", flush=True)


def verify(root, output):
    import gc
    from datetime import UTC, datetime
    from importlib.metadata import version

    import torch
    from lm_eval.tasks import TaskManager
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report = {
        "offline": True,
        "verified_at_utc": datetime.now(UTC).isoformat(),
        "versions": {
            name: version(name) for name in ("transformers", "datasets", "lm_eval")
        },
        "models": {},
        "tasks": {},
        "errors": {},
        "dataset_revisions": {
            repo: metadata(root, "datasets", repo, offline=True)["sha"]
            for repo in DATASETS
            if (
                root / "revisions" / "datasets" / (repo.replace("/", "--") + ".json")
            ).is_file()
        },
    }
    for repo in MODELS:
        try:
            rev = (
                root / "hub" / ("models--" + repo.replace("/", "--")) / "refs/main"
            ).read_text()
            tokenizer = AutoTokenizer.from_pretrained(
                repo, revision=rev, local_files_only=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                repo, revision=rev, local_files_only=True, dtype="auto"
            )
            with torch.inference_mode():
                logits = model(**tokenizer("Offline test", return_tensors="pt")).logits
                if not logits.isfinite().all():
                    raise FloatingPointError("Nonfinite CPU logits")
            report["models"][repo] = {
                "revision": rev,
                "parameters": model.num_parameters(),
                "weight_files": {
                    item["rfilename"]: {
                        "bytes": item["size"],
                        "sha256": item["lfs"]["sha256"],
                    }
                    for item in metadata(root, "models", repo, offline=True)["siblings"]
                    if "/" not in item["rfilename"]
                    and item["rfilename"].endswith(".safetensors")
                },
                "offline_forward": True,
            }
            del model
            gc.collect()
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            FloatingPointError,
        ) as exc:
            report["errors"][repo] = f"{type(exc).__name__}: {exc}"
        save(output, report)
    manager = TaskManager()
    for name in TASKS:
        try:
            subjects = {}
            for leaf, task in manager.load(name)["tasks"].items():
                config = task.config
                split = config.test_split or config.validation_split
                num_eval = len(task.eval_docs)
                if num_eval < 1:
                    raise ValueError(f"Empty {leaf}/{split}")
                stats = {"evaluation_split": split, "rows": num_eval}
                if name in ("mmlu", "ceval-valid", "cmmlu"):
                    n = len(task.fewshot_docs())
                    if n < 5:
                        raise ValueError(f"Insufficient fewshot examples in {leaf}")
                    task.set_fewshot_seed(0)
                    if not task.fewshot_context(task.eval_docs[0], num_fewshot=5):
                        raise ValueError(f"Empty five-shot prompt in {leaf}")
                    stats.update(fewshot_split=config.fewshot_split, fewshot_rows=n)
                subjects[leaf] = stats
            expected = {"mmlu": 57, "ceval-valid": 52, "cmmlu": 67}.get(name, 1)
            if len(subjects) != expected:
                raise ValueError(f"Expected {expected} subjects, found {len(subjects)}")
            report["tasks"][name] = subjects
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            FloatingPointError,
        ) as exc:
            report["errors"][name] = f"{type(exc).__name__}: {exc}"
        save(output, report)
    if report["errors"]:
        raise SystemExit(f"Offline checks failed: {report['errors']}")


if __name__ == "__main__":
    main()
