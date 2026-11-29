"""Append curriculum shards by processing one immutable Parquet input at a time."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from src.tokenizer.train_tokenizer import SPECIAL

from .decontaminate import load_filter, normalize
from .download_pretrain import CONFIG, RAW, catalog, fetch, write_json

OUT = Path("data/processed")
TOK = Path("checkpoints/tokenizer")
SHARD_SIZE = 100_000_000


def documents(path, source, phase, zh_cutoff=0, matcher=None, heldout=()):
    field = {"fineweb": "int_score", "cosmopedia": "format", "opencsg": "score"}.get(
        source
    )
    columns = ["text", field] if field else ["text"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        texts = []
        for row in batch.to_pylist():
            text = row["text"]
            if (
                not text
                or text in heldout
                or ("<|" in text and any(mark in text for mark in SPECIAL))
            ):
                continue
            if source == "fineweb" and row[field] < (4 if phase == "B" else 3):
                continue
            if phase == "B" and source == "cosmopedia" and row[field] != "textbook":
                continue
            if phase == "B" and source == "opencsg" and row[field] < zh_cutoff:
                continue
            if (
                matcher is not None
                and next(matcher.iter(normalize(text)), None) is not None
            ):
                continue
            texts.append(text)
        if texts:
            yield texts


def write_file(
    batches, encoder, directory, stem, budget, shard_size=SHARD_SIZE, validation=None
):
    """Orphan outputs from an interrupted file are overwritten at the same names."""
    directory.mkdir(parents=True, exist_ok=True)
    records = []

    def encoded():
        for texts in batches:
            for text, item in zip(
                texts,
                encoder.encode_batch(texts, add_special_tokens=False),
                strict=True,
            ):
                yield text, np.asarray(item.ids + [0], dtype="<u2")

    stream = encoded()
    total = 0
    while total < budget:
        path = directory / f"{stem}-{len(records):03}.bin"
        temp = path.with_suffix(".tmp")
        tokens = byte_count = docs = 0
        with temp.open("wb") as out:
            for text, ids in stream:
                out.write(ids)
                tokens += len(ids)
                byte_count += len(text.encode())
                docs += 1
                if validation is not None and len(validation) < 1024:
                    validation.append(text)
                if tokens >= shard_size or total + tokens >= budget:
                    break
        if not tokens:
            temp.unlink()
            break
        if temp.stat().st_size != 2 * tokens:
            raise OSError(f"Incorrect shard length: {temp}")
        temp.replace(path)
        records.append(
            {
                "file": path.name,
                "tokens": tokens,
                "bytes": byte_count,
                "documents": docs,
            }
        )
        total += tokens
    return records


def state(split, signature):
    path = OUT / split / "manifest.json"
    if not path.exists():
        return {"tokenizer": signature, "shards": [], "counts": {}, "next_file": {}}
    manifest = json.loads(path.read_text())
    if manifest["tokenizer"] != signature:
        raise ValueError(f"{split} tokenizer signature mismatch")
    for record in manifest["shards"]:
        shard = path.parent / record["file"]
        if shard.stat().st_size != 2 * record["tokens"]:
            raise ValueError(f"Invalid shard length: {shard}")
    return manifest


def append(phase, goal, encoder, signature, heldout=()):
    mix = CONFIG["mix"][phase]
    current = state(phase, signature)
    other = state("B" if phase == "A" else "A", signature)
    cursors = current["next_file"]
    counts = current["counts"]
    if sum(counts.values()) >= goal:
        return
    matcher = load_filter() if phase == "B" else None
    for source, fraction in mix.items():
        while counts.get(source, 0) < round(goal * fraction):
            index = max(
                cursors.get(source, 0),
                other.get("next_file", {}).get(source, 0),
            )
            reserved_validation_files = int(source in {"fineweb", "opencsg"})
            if index >= len(catalog(source)["files"]) - reserved_validation_files:
                raise ValueError(f"Training files exhausted for {source}")
            path = fetch(source, index, temporary=True)
            cutoff = 0
            if phase == "B" and source == "opencsg":
                threshold = RAW / source / "p80.json"
                if not threshold.exists():
                    scores = next(
                        pq.ParquetFile(path).iter_batches(
                            batch_size=16384, columns=["score"]
                        )
                    )
                    write_json(
                        threshold, float(np.quantile(scores.column(0).to_numpy(), 0.8))
                    )
                cutoff = json.loads(threshold.read_text())
            records = write_file(
                documents(path, source, phase, cutoff, matcher, heldout),
                encoder,
                OUT / phase,
                f"{source}-{index:05}",
                round(goal * fraction) - counts.get(source, 0),
            )
            current["shards"].extend(records)
            counts[source] = counts.get(source, 0) + sum(x["tokens"] for x in records)
            cursors[source] = index + 1
            write_json(OUT / phase / "manifest.json", current)
            if path.is_relative_to(RAW / "stream-cache"):
                path.unlink()
            print(
                json.dumps(
                    {
                        "split": phase,
                        "source": source,
                        "file_index": index,
                        "tokens": sum(counts.values()),
                        "timestamp": time.time(),
                    }
                ),
                flush=True,
            )


def training_texts(source):
    for index in range(len(catalog(source)["files"]) - 1):
        for batch in documents(fetch(source, index), source, "A"):
            yield from batch


def bootstrap():
    """Fresh checkout: sample training files for BPE; reserve the last EN/ZH files for validation."""
    import yaml

    from src.tokenizer.train_tokenizer import train

    if not (TOK / "tokenizer.json").exists():
        spec = yaml.safe_load(Path("configs/tokenizer.yaml").read_text())
        english = round(spec["sample_bytes"] * spec["en_fraction"])
        fineweb = round(english * 60 / 65)
        quotas = {
            "fineweb": fineweb,
            "cosmopedia": english - fineweb,
            "opencsg": spec["sample_bytes"] - english,
        }
        sample_path = RAW / "tokenizer_sample.jsonl"
        temp = sample_path.with_suffix(".tmp")
        RAW.mkdir(parents=True, exist_ok=True)
        stats = {}
        with temp.open("w", encoding="utf-8") as handle:
            for source, quota in quotas.items():
                count = size = 0
                for text in training_texts(source):
                    handle.write(json.dumps(text, ensure_ascii=False) + "\n")
                    count += 1
                    size += len(text.encode())
                    if size >= quota:
                        break
                if size < quota:
                    raise ValueError(f"Insufficient training text for {source}")
                stats[source] = {"documents": count, "bytes": size}
        temp.replace(sample_path)
        with sample_path.open(encoding="utf-8") as handle:
            train((json.loads(line) for line in handle), TOK, spec["vocab_size"])
        write_json(TOK / "sample.json", {"sources": stats, "quotas": quotas})
    encoder = Tokenizer.from_file(str(TOK / "tokenizer.json"))
    signature = hashlib.sha256((TOK / "tokenizer.json").read_bytes()).hexdigest()
    sampled = None
    for split, source in [("val_en", "fineweb"), ("val_zh", "opencsg")]:
        state_path = OUT / split / "manifest.json"
        if not state_path.exists():
            reference = []
            batches = documents(fetch(source, -1), source, "val")
            if sampled is None:
                with (RAW / "tokenizer_sample.jsonl").open(encoding="utf-8") as handle:
                    sampled = {hash(json.loads(line)) for line in handle}
            unseen = (
                [text for text in batch if hash(text) not in sampled]
                for batch in batches
            )
            records = write_file(
                unseen, encoder, OUT / split, split, 10_000_000, validation=reference
            )
            total = sum(record["tokens"] for record in records)
            if total < 10_000_000:
                raise ValueError(
                    f"Reserved validation file for {source} has too few tokens"
                )
            write_json(OUT / split / "reference.json", reference)
            write_json(
                state_path,
                {"tokenizer": signature, "shards": records, "counts": {source: total}},
            )
        record = state(split, signature)["shards"][0]
        path = OUT / split / record["file"]
        target = OUT / (split + ".bin")
        if not target.exists():
            target.hardlink_to(path)
        if (
            path.stat().st_size != 2 * record["tokens"]
            or target.stat().st_size != path.stat().st_size
        ):
            raise ValueError(f"Invalid validation length for {split}")
    return encoder, signature


def validation_texts(encoder):
    texts = set()
    for split in ("val_en", "val_zh"):
        folder = OUT / split
        record = json.loads((folder / "manifest.json").read_text())["shards"][0]
        tokens = np.memmap(folder / record["file"], dtype="<u2", mode="r")
        start = 0
        for end in np.flatnonzero(tokens == 0):
            texts.add(encoder.decode(tokens[start:end].tolist()))
            start = end + 1
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--b-tokens", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    os.environ["RAYON_NUM_THREADS"] = str(args.workers)
    if not (RAW / "pipeline_start.json").exists():
        write_json(RAW / "pipeline_start.json", {"timestamp": time.time()})
    encoder, signature = bootstrap()
    heldout = validation_texts(encoder)
    for phase, goal in [("A", args.a_tokens), ("B", args.b_tokens)]:
        if goal:
            append(phase, goal, encoder, signature, heldout)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    directory = os.open(OUT, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
    finally:
        os.close(directory)
