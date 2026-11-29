"""Verify pilot manifests before reporting the measured 2B checkpoint."""

import argparse
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from .download_pretrain import CONFIG, RAW, write_json
from .pretrain_dataset import Shards


def report(log, processed=Path("data/processed")):
    rates = defaultdict(list)
    attempts = defaultdict(int)
    marker = {}
    lines = log.read_text().splitlines()
    prefetch = log.with_name("prefetch.log")
    if prefetch.exists():
        lines.extend(prefetch.read_text().splitlines())
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "downloaded_bytes" in row:
            rates[row["source"]].append(row["downloaded_bytes"] / row["seconds"] / 1e6)
            attempts[row["source"]] += row["retry"]
        if "split" in row:
            marker[row["split"]] = row
    con = sqlite3.connect(RAW / "documents.sqlite")
    audit = {}
    for split in ["val_en", "val_zh", "A"]:
        shards = Shards(processed / split, verify=True)
        manifest = shards.manifest
        docs = sum(s["documents"] for s in manifest["shards"])
        tokens = sum(s["tokens"] for s in manifest["shards"])
        expected = 2_000_000_000 if split == "A" else 10_000_000
        if tokens < expected or tokens != sum(manifest["counts"].values()):
            raise ValueError(f"{split} is incomplete")
        for part, record in zip(shards.parts, manifest["shards"], strict=True):
            eos = 0
            for start in range(0, len(part), 2_000_000):
                block = part[start : start + 2_000_000]
                if int(block.max()) >= 49152:
                    raise ValueError(f"{split} has out-of-vocabulary token IDs")
                eos += int(np.count_nonzero(block == 0))
            if eos != record["documents"] or part[-1] != 0:
                raise ValueError(f"Document boundaries differ in {record['file']}")
        audit[split] = {
            "tokens": tokens,
            "docs": docs,
            "shards": len(shards.parts),
            "sources": manifest["counts"],
        }
    training = Shards(processed / "A")
    rng = np.random.default_rng(CONFIG["seed"])
    offsets = rng.integers(0, audit["A"]["tokens"] - 2048, size=8192)
    start = time.perf_counter()
    for offset in offsets:
        tokens, _ = training.window(int(offset), 2048)
        tokens.astype(np.int64)
    io_rate = len(offsets) * 2048 / (time.perf_counter() - start)
    duplicates = con.execute(
        "SELECT count(*) FROM (SELECT digest FROM docs GROUP BY digest HAVING count(DISTINCT split)>1)"
    ).fetchone()[0]
    if duplicates:
        raise ValueError("Training and validation share normalized documents")
    m = json.loads(Path("outputs/tokenizer_metrics.json").read_text())
    elapsed = (
        marker["A"]["timestamp"]
        - json.loads((RAW / "pipeline_start.json").read_text())["timestamp"]
    )
    throughput = audit["A"]["tokens"] / elapsed
    probe_path = RAW / "range_rates.json"
    probes = json.loads(probe_path.read_text()) if probe_path.exists() else {}
    sources = {}
    for name, spec in CONFIG["sources"].items():
        cat = json.loads((RAW / name / "catalog.json").read_text())
        sources[name] = {
            "url": "https://huggingface.co/datasets/" + spec["repo"],
            "revision": cat["revision"],
            "download_MB_s": rates[name],
            "range_probe": probes.get(name),
            "retries": attempts[name],
        }
    encoder = Tokenizer.from_file("checkpoints/tokenizer/tokenizer.json")
    for source, files in con.execute("SELECT source,file FROM cursors"):
        cat = json.loads((RAW / source / "catalog.json").read_text())
        compressed = sum(f["size"] for f in cat["files"][:files])
        yields = {}
        for split in ("A", "B"):
            overall = con.execute(
                "SELECT sum(bytes) FROM docs WHERE source=? AND split=?",
                (source, split),
            ).fetchone()[0]
            sample = [
                r[0]
                for r in con.execute(
                    "SELECT text FROM docs WHERE source=? AND split=? ORDER BY id LIMIT 512",
                    (source, split),
                )
            ]
            if not sample:
                continue
            tokens = sum(
                len(s.ids) + 1
                for s in encoder.encode_batch(sample, add_special_tokens=False)
            )
            bytes_sampled = sum(len(t.encode()) for t in sample)
            yields[split] = overall * tokens / bytes_sampled / compressed
        sources[source]["estimated_clean_tokens_per_downloaded_byte"] = yields
        needed = []
        for split, fraction in [("A", 0.8), ("B", 0.2)]:
            quota = 22e9 * fraction * CONFIG["mix"][split].get(source, 0.0)
            if quota and split in yields:
                needed.append(max(0, quota / yields[split] - compressed))
        if needed and rates[source]:
            sources[source]["estimated_more_download_hours_for_22B"] = (
                max(needed) / np.median(rates[source]) / 1e6 / 3600
            )
    result = {
        "shards": audit,
        "sources": sources,
        "overlap_documents": duplicates,
        "tokenizer": m,
        "memmap_cached_random_read_tokens_s": io_rate,
        "preparation_seconds": elapsed,
        "pilot_tokens_s": throughput,
        "same_mix_linear_extrapolation_hours": (22e9 - audit["A"]["tokens"])
        / throughput
        / 3600,
    }
    write_json(Path("outputs/pilot_report.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    print(json.dumps(report(parser.parse_args().log), indent=2))
