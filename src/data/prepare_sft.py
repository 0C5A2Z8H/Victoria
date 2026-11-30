"""Build reproducible, decontaminated bilingual ChatML splits from pinned sources."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from src.data.decontaminate import load_filter, normalize
from src.data.download_pretrain import write_json
from src.tokenizer.train_tokenizer import SPECIAL


def select_messages(row):
    messages = row.get("messages") or row.get("conversations")
    if messages is None and isinstance(row.get("instruction"), str):
        prompt = row["instruction"]
        if row.get("input"):
            prompt += "\n" + row["input"]
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": row.get("output", row.get("response"))},
        ]
    if not isinstance(messages, list) or not messages:
        return None
    result = []
    expected = "user"
    for item in messages:
        if not isinstance(item, dict):
            return None
        role = item.get("role") or {
            "human": "user",
            "gpt": "assistant",
            "system": "system",
        }.get(item.get("from"))
        content = item.get("content", item.get("value"))
        if role != expected and not (not result and role == "system"):
            return None
        if (
            not isinstance(content, str)
            or not content.strip()
            or any(s in content for s in SPECIAL)
        ):
            return None
        result.append({"role": role, "content": content.strip()})
        expected = "assistant" if role == "user" else "user"
    return result if result[-1]["role"] == "assistant" else None


def normalized_key(messages):
    parts = [(m["role"], normalize(m["content"])) for m in messages]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def rows(name, spec, raw, digests):
    for file in spec["files"]:
        directory = raw / name
        path = directory / file
        if not path.is_file():
            path = Path(
                hf_hub_download(
                    spec["repo"],
                    file,
                    revision=spec["revision"],
                    repo_type="dataset",
                    local_dir=directory,
                )
            )
        if file_sha256(path) != digests[file]:
            raise ValueError(f"Source file differs from pinned LFS object: {path}")
        if path.suffix == ".parquet":
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=128, use_threads=False
            ):
                yield from batch.to_pylist()
        else:
            with path.open() as handle:
                yield from (json.loads(line) for line in handle if line.strip())


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lengths_summary(lengths):
    return dict(
        zip(
            ("min", "p50", "p90", "p95", "p99", "max"),
            np.percentile(lengths, [0, 50, 90, 95, 99, 100], method="nearest").tolist(),
            strict=True,
        )
    )


def build(config):
    catalog = yaml.safe_load(Path("configs/datasets.yaml").read_text())
    specs = catalog["sft_sources"]
    tokenizer_path = Path(config["tokenizer"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    matcher = load_filter()
    rng = random.Random(config["seed"])
    seen, prompts = set(), set()
    offsets = {"train": [], "val": []}
    lengths = {split: [] for split in offsets}
    filtered, counts = {}, {}
    dest = Path(config["output"])
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        with (tmp / "rows").open("w+b") as spool:
            for name, quota in config["sources"].items():
                rejected = Counter()
                total = quota["train"] + quota["val"]
                val_indices = set(rng.sample(range(total), quota["val"]))
                accepted = 0
                for row in rows(
                    name, specs[name], Path(config["raw"]), catalog["sft_lfs_sha256"]
                ):
                    msgs = select_messages(row)
                    if msgs is None:
                        rejected["invalid_messages"] += 1
                        continue
                    prompt = next(m["content"] for m in msgs if m["role"] == "user")
                    has_han = re.search(r"[\u3400-\u9fff]", prompt)
                    if (
                        quota["language"] == "zh"
                        and not has_han
                        or quota["language"] == "en"
                        and (
                            len(re.findall(r"[\u3400-\u9fff]", prompt)) > 5
                            or not re.search("[a-zA-Z]", prompt)
                        )
                    ):
                        rejected["language"] += 1
                        continue
                    key = normalized_key(msgs)
                    pkey = hashlib.sha256(normalize(prompt).encode()).digest()
                    if key in seen or pkey in prompts:
                        rejected["duplicate"] += 1
                        continue
                    if any(
                        next(matcher.iter(normalize(m["content"])), None) for m in msgs
                    ):
                        rejected["benchmark_match"] += 1
                        continue
                    text = "".join(
                        "<|im_start|>{role}\n{content}<|im_end|>\n".format(**m)
                        for m in msgs
                    )
                    length = len(tokenizer.encode(text, add_special_tokens=False).ids)
                    if length > config["max_length"]:
                        rejected["too_long"] += 1
                        continue
                    split = "val" if accepted in val_indices else "train"
                    seen.add(key)
                    prompts.add(pkey)
                    offsets[split].append(spool.tell())
                    lengths[split].append(length)
                    record = {
                        "id": key,
                        "language": quota["language"],
                        "source": name,
                        "messages": msgs,
                        "tokens": length,
                    }
                    spool.write(
                        (json.dumps(record, ensure_ascii=False) + "\n").encode()
                    )
                    accepted += 1
                    if accepted == total:
                        break
                if accepted != total:
                    raise ValueError(f"{name}: only {accepted} accepted of {total}")
                filtered[name] = dict(rejected)
                counts[name] = quota
                print(name, accepted, rejected, flush=True)
            for split, positions in offsets.items():
                rng.shuffle(positions)
                with (tmp / f"{split}.jsonl").open("wb") as out:
                    for offset in positions:
                        spool.seek(offset)
                        out.write(spool.readline())
        manifest = {
            "seed": config["seed"],
            "tokenizer": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "counts": counts,
            "sources": specs,
            "filtered": filtered,
            "normalized_unique": len(seen),
            "unique_first_user_prompts": len(prompts),
            "splits": {
                s: {
                    "count": len(v),
                    "sha256": file_sha256(tmp / f"{s}.jsonl"),
                    "tokens": lengths_summary(v),
                    "total_tokens": sum(v),
                }
                for s, v in lengths.items()
            },
        }
        write_json(tmp / "manifest.json", manifest)
        for name in itertools.chain((f"{s}.jsonl" for s in offsets), ["manifest.json"]):
            (tmp / name).replace(dest / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/sft_general.yaml"))
    build(yaml.safe_load(parser.parse_args().config.read_text()))
