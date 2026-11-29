"""Build the pilot and extend it using deterministic, resumable source cursors."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer

from src.tokenizer.train_tokenizer import SPECIAL, train

from .corpus import identity, partition
from .decontaminate import load_filter, normalize
from .download_pretrain import CONFIG, RAW, catalog, fetch, write_json

OUT = Path("data/processed")
TOK = Path("checkpoints/tokenizer")
SHARD = 100_000_000


def database():
    con = sqlite3.connect(RAW / "documents.sqlite")
    con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, digest BLOB UNIQUE,
            source TEXT, split TEXT, text TEXT, bytes INTEGER);
        CREATE INDEX IF NOT EXISTS scan ON docs(source,split,id);
        CREATE TABLE IF NOT EXISTS cursors(source TEXT PRIMARY KEY, file INTEGER);
    """)
    return con


def set_filter(matcher):
    global benchmark_filter
    benchmark_filter = matcher


def clean_batch(batch, *, source, field, cutoff):
    rows = []
    for record in batch.to_pylist():
        text = record["text"]
        if not text or any(s in text for s in SPECIAL):
            continue
        key = identity(text)
        split = partition(key)
        if source.startswith("wiki") and split == "A":
            continue
        if source == "fineweb" and record[field] < (4 if split == "B" else 3):
            continue
        if split == "B" and source == "opencsg" and record[field] < cutoff:
            continue
        if split == "B" and source == "cosmopedia" and record[field] != "textbook":
            continue
        if next(benchmark_filter.iter(normalize(text)), None) is not None:
            continue
        rows.append((key, source, split, text, len(text.encode())))
    return rows


def ingest(con, source, matcher, workers=12):
    row = con.execute("SELECT file FROM cursors WHERE source=?", (source,)).fetchone()
    index = row[0] if row else 0
    parquet = pq.ParquetFile(fetch(source, index))
    field = {"fineweb": "int_score", "opencsg": "score", "cosmopedia": "format"}.get(
        source
    )
    cutoff = 0
    if source == "opencsg":
        threshold = RAW / source / "p80.json"
        if not threshold.exists():
            scores = next(parquet.iter_batches(batch_size=16384, columns=["score"]))
            write_json(threshold, float(np.quantile(scores.column(0).to_numpy(), 0.8)))
        cutoff = json.loads(threshold.read_text())
    batches = parquet.iter_batches(
        batch_size=256, columns=["text"] + ([field] if field else [])
    )
    convert = partial(clean_batch, source=source, field=field, cutoff=cutoff)
    # Keep the writer ordered and limit outstanding text, even on the largest source files.
    with (
        con,
        ProcessPoolExecutor(
            workers,
            initializer=set_filter,
            initargs=(matcher,),
            mp_context=multiprocessing.get_context("spawn"),
        ) as cleaners,
    ):
        while group := list(islice(batches, 2 * workers)):
            for rows in cleaners.map(convert, group):
                con.executemany(
                    "INSERT OR IGNORE INTO docs(digest,source,split,text,bytes) VALUES(?,?,?,?,?)",
                    rows,
                )
        con.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)", (source, index + 1))


def sample(con, matcher):
    spec = yaml.safe_load(Path("configs/tokenizer.yaml").read_text())
    english = round(spec["sample_bytes"] * spec["en_fraction"])
    chinese = round(spec["sample_bytes"] * spec["zh_fraction"])
    if english + chinese != spec["sample_bytes"]:
        raise ValueError("Tokenizer sampling fractions must sum to one")
    mix = CONFIG["mix"]["A"]
    fineweb = round(english * mix["fineweb"] / (mix["fineweb"] + mix["cosmopedia"]))
    recipe = {"fineweb": fineweb, "cosmopedia": english - fineweb, "opencsg": chinese}
    for source, quota in recipe.items():
        while (
            con.execute(
                "SELECT coalesce(sum(bytes),0) FROM docs WHERE source=? AND split='A'",
                (source,),
            ).fetchone()[0]
            < quota
        ):
            ingest(con, source, matcher)
    sample_path = RAW / "tokenizer_sample.jsonl"
    metadata = RAW / "tokenizer_sample.json"
    if not metadata.exists() or not sample_path.exists():
        selected = {}
        temp = sample_path.with_suffix(".tmp")
        digest = hashlib.sha256()
        with temp.open("wb") as handle:
            for source, quota in recipe.items():
                seen = count = 0
                query = "SELECT id,bytes FROM docs WHERE source=? AND split='A' ORDER BY digest"
                for row_id, size in con.execute(query, (source,)):
                    text = con.execute(
                        "SELECT text FROM docs WHERE id=?", (row_id,)
                    ).fetchone()[0]
                    line = (json.dumps(text, ensure_ascii=False) + "\n").encode()
                    handle.write(line)
                    digest.update(line)
                    seen += size
                    count += 1
                    if seen >= quota:
                        break
                selected[source] = {"bytes": seen, "documents": count}
        temp.replace(sample_path)
        write_json(
            metadata,
            {"sources": selected, "sha256": digest.hexdigest(), "quotas": recipe},
        )
    stats = json.loads(metadata.read_text())
    if stats["quotas"] != recipe:
        raise ValueError(
            "Stored tokenizer sample belongs to a different sampling recipe"
        )

    def documents():
        with sample_path.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)

    train(documents(), TOK, spec["vocab_size"])
    write_json(TOK / "sample.json", stats)


def init_worker(path):
    global encoder
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    encoder = Tokenizer.from_file(path)


def encode(texts):
    return [
        np.asarray(item.ids + [0], dtype="<u2")
        for item in encoder.encode_batch(texts, add_special_tokens=False)
    ]


def pack(con, matcher, split, goal, pool):
    stage = split if split in {"A", "B"} else "val"
    mix = CONFIG["mix"].get(split, {"fineweb" if split == "val_en" else "opencsg": 1.0})
    directory = OUT / split
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    signature = hashlib.sha256((TOK / "tokenizer.json").read_bytes()).hexdigest()
    state = (
        json.loads(manifest.read_text())
        if manifest.exists()
        else {"tokenizer": signature, "shards": [], "cursors": {}, "counts": {}}
    )
    if state["tokenizer"] != signature:
        raise ValueError("Existing shards use a different tokenizer")
    counts = Counter(state["counts"])
    while sum(counts.values()) < goal:
        index = len(state["shards"])
        final = directory / f"{index:05}.bin"
        temp = final.with_suffix(".tmp")
        written = docs = raw_bytes = 0
        # Whole document boundaries retain exact byte denominators for validation.
        limit = min(SHARD, goal - sum(counts.values()))
        with temp.open("wb") as out:
            while written < limit:
                source = min(mix, key=lambda s: counts[s] / mix[s])
                cursor = state["cursors"].get(source, 0)
                rows = con.execute(
                    "SELECT id,text,bytes FROM docs WHERE source=? AND split=? AND id>? ORDER BY id LIMIT 1024",
                    (source, stage, cursor),
                ).fetchall()
                if not rows:
                    ingest(con, source, matcher)
                    continue
                ids = pool.map(
                    encode,
                    [[r[1] for r in rows[i : i + 32]] for i in range(0, len(rows), 32)],
                )
                arrays = (a for batch in ids for a in batch)
                for (row_id, _, size), arr in zip(rows, arrays):
                    out.write(arr.tobytes())
                    written += len(arr)
                    counts[source] += len(arr)
                    raw_bytes += size
                    docs += 1
                    state["cursors"][source] = row_id
                    if written >= limit:
                        break
        with temp.open("rb") as handle:
            checksum = hashlib.file_digest(handle, "sha256").hexdigest()
        temp.replace(final)
        state["shards"].append(
            {
                "file": final.name,
                "tokens": written,
                "documents": docs,
                "bytes": raw_bytes,
                "sha256": checksum,
            }
        )
        state["counts"] = dict(counts)
        write_json(manifest, state)
        print(
            json.dumps(
                {
                    "split": split,
                    "tokens": sum(counts.values()),
                    "timestamp": time.time(),
                }
            ),
            flush=True,
        )
    if stage == "val":
        target = OUT / (split + ".bin")
        if not target.exists():
            if len(state["shards"]) != 1:
                raise ValueError("Expected one validation file")
            target.hardlink_to(directory / state["shards"][0]["file"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-tokens", type=int, default=2_000_000_000)
    parser.add_argument("--b-tokens", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    lock = (RAW / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    timing = RAW / "pipeline_start.json"
    if not timing.exists():
        write_json(timing, {"timestamp": time.time()})
    matcher = load_filter()
    con = database()
    fs = HfFileSystem()
    for name in CONFIG["sources"]:
        info = catalog(name)
        # Validate actual data and scoring columns for every route before sampling.
        path = f"datasets/{info['repo']}@{info['revision']}/{info['files'][0]['path']}"
        with fs.open(path, "rb", block_size=2**20) as handle:
            pf = pq.ParquetFile(handle)
            assert (
                next(pf.iter_batches(batch_size=1, columns=["text"]))
                .column(0)[0]
                .as_py()
            )
    if not (TOK / "sample.json").exists():
        sample(con, matcher)
    with ProcessPoolExecutor(
        args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=init_worker,
        initargs=(str(TOK / "tokenizer.json"),),
    ) as pool:
        for split, goal in [
            ("val_en", 10_000_000),
            ("val_zh", 10_000_000),
            ("A", args.a_tokens),
            ("B", args.b_tokens),
        ]:
            if goal:
                pack(con, matcher, split, goal, pool)


if __name__ == "__main__":
    main()
