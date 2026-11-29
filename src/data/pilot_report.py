"""Verify pilot manifests before reporting the measured 2B checkpoint."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from .download_pretrain import CONFIG, RAW, write_json
from .pretrain_dataset import Shards


def report(log, processed=Path("data/processed")):
    rates = defaultdict(list)
    attempts = defaultdict(int)
    marker = {}
    for line in log.read_text().splitlines():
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
        audit[split] = {
            "tokens": tokens,
            "docs": docs,
            "shards": len(shards.parts),
            "sources": manifest["counts"],
        }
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
    sources = {}
    for name, spec in CONFIG["sources"].items():
        cat = json.loads((RAW / name / "catalog.json").read_text())
        sources[name] = {
            "url": "https://huggingface.co/datasets/" + spec["repo"],
            "revision": cat["revision"],
            "download_MB_s": rates[name],
            "retries": attempts[name],
        }
    result = {
        "shards": audit,
        "sources": sources,
        "overlap_documents": duplicates,
        "tokenizer": m,
        "preparation_seconds": elapsed,
        "pilot_tokens_s": throughput,
        "remaining_22B_hours": (22e9 - audit["A"]["tokens"]) / throughput / 3600,
    }
    write_json(Path("outputs/pilot_report.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    print(json.dumps(report(parser.parse_args().log), indent=2))
