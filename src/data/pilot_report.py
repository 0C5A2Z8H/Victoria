"""Summarize measured pilot throughput and training/validation token inventories."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .download_pretrain import RAW, write_json
from .pretrain_dataset import Shards


def report(log):
    rates = {}
    retries = {}
    finished = None
    for file in (log, log.with_name("prefetch.log")):
        if not file.exists():
            continue
        for line in file.read_text().splitlines():
            if not line.startswith("{"):
                continue
            event = json.loads(line)
            if "downloaded_bytes" in event:
                name = event["source"]
                retries[name] = retries.get(name, 0) + event.get("retry", 0)
                rates.setdefault(event["source"], []).append(
                    event["downloaded_bytes"] / 1e6 / event["seconds"]
                )
            if event.get("split") == "A":
                finished = event["timestamp"]
    inventory = {}
    for name, target in [
        ("val_en", 10_000_000),
        ("val_zh", 10_000_000),
        ("A", 2_000_000_000),
    ]:
        parts = Shards(Path("data/processed") / name)
        total = sum(len(p) for p in parts.parts)
        if total != sum(parts.manifest["counts"].values()) or total < target:
            raise ValueError(f"Incomplete {name}: {total:,} tokens")
        inventory[name] = {
            "tokens": total,
            "shards": len(parts.parts),
            "sources": parts.manifest["counts"],
        }
    elapsed = (
        finished - json.loads((RAW / "pipeline_start.json").read_text())["timestamp"]
    )
    training = Shards(Path("data/processed/A"))
    offsets = np.random.default_rng(601).integers(
        0, inventory["A"]["tokens"] - 2048, size=4096
    )
    start = time.perf_counter()
    for offset in offsets:
        ids, _ = training.window(int(offset), 2048)
        ids.astype(np.int64)
    read_rate = len(offsets) * 2048 / (time.perf_counter() - start)
    result = {
        "shards": inventory,
        "download_MB_s": rates,
        "download_retries": retries,
        "cached_random_read_tokens_s": read_rate,
        "preparation_seconds": elapsed,
        "pilot_tokens_s": inventory["A"]["tokens"] / elapsed,
        "tokenizer": json.loads(Path("outputs/tokenizer_metrics.json").read_text()),
    }
    write_json(Path("outputs/pilot_report.json"), result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("log", type=Path)
    print(json.dumps(report(cli.parse_args().log), indent=2))
