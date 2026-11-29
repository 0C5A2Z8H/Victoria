"""Build normalized substring fingerprints from public benchmark evaluation splits."""

import csv
import io
import json
import re
import time
import unicodedata
import zipfile
from concurrent.futures import ThreadPoolExecutor

import ahocorasick
import pyarrow.parquet as pq
import requests

from .download_pretrain import RAW, write_json

# Parquet exports allow streaming without executing a remote dataset loader.
BENCHMARKS = {
    "Salesforce/wikitext": ("wikitext-2-raw-v1", ["text"]),
    "EleutherAI/lambada_openai": ("en", ["text"]),
    "Rowan/hellaswag": (None, ["ctx"]),
    "allenai/winogrande": ("winogrande_xl", ["sentence"]),
    "allenai/ai2_arc": (None, ["question"]),
    "cais/mmlu": ("all", ["question"]),
    "ceval/ceval-exam": (None, ["question"]),
}


def get(url, **kwargs):
    for attempt in range(5):
        try:
            response = requests.get(url, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def load_filter():
    directory = RAW / "benchmark_fingerprints"
    original = directory / "originals.json"
    if not original.exists():
        texts = []
        urls = [
            "https://yonatanbisk.com/piqa/data/" + name
            for name in ("valid.jsonl", "tests.jsonl")
        ]
        for url in urls:
            response = get(url, timeout=60)
            response.raise_for_status()
            texts.extend(
                json.loads(line)["goal"]
                for line in response.content.splitlines()
                if line.strip()
            )
        urls.append("https://codeload.github.com/haonan-li/CMMLU/zip/refs/heads/master")
        response = get(urls[-1], timeout=90)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            files = [
                n for n in archive.namelist() if "/data/" in n and n.endswith(".csv")
            ]
            if not files:
                raise ValueError("CMMLU archive does not contain CSV data")
            for name in files:
                with archive.open(name) as source:
                    texts.extend(
                        row["Question"]
                        for row in csv.DictReader(
                            io.TextIOWrapper(source, encoding="utf-8-sig")
                        )
                    )
        write_json(
            original,
            {
                "files": urls,
                "patterns": sorted(
                    {normalize(t)[:64] for t in texts if len(normalize(t)) >= 16}
                ),
            },
        )
    patterns = set(json.loads(original.read_text())["patterns"])
    for repo, (config, columns) in BENCHMARKS.items():
        path = directory / (repo.replace("/", "_") + ".json")
        if not path.exists():
            response = get(
                "https://datasets-server.huggingface.co/parquet",
                params={"dataset": repo},
                timeout=60,
            )
            response.raise_for_status()
            entries = response.json()["parquet_files"]
            chosen = [
                e
                for e in entries
                if (config is None or config == e["config"])
                and e["split"] in {"test", "validation", "val", "dev"}
            ]
            if not chosen:
                raise ValueError(f"Missing benchmark evaluation files for {repo}")
            unique = set()

            def read_entry(entry, columns=columns):
                result = set()
                data = get(entry["url"], timeout=90)
                data.raise_for_status()
                import pyarrow as pa

                parquet = pq.ParquetFile(pa.BufferReader(data.content))
                field = next(c for c in columns if c in parquet.schema_arrow.names)
                for batch in parquet.iter_batches(columns=[field]):
                    for raw in batch.column(0).to_pylist():
                        sample = normalize(raw or "")
                        if len(sample) >= 16:
                            start = max(0, (len(sample) - 64) // 2)
                            result.add(sample[start : start + 64])
                return result

            with ThreadPoolExecutor(6) as pool:
                for group in pool.map(read_entry, chosen):
                    unique.update(group)
            if not unique:
                raise ValueError(f"No usable fingerprints for {repo}")
            write_json(
                path, {"files": [e["url"] for e in chosen], "patterns": sorted(unique)}
            )
        patterns.update(json.loads(path.read_text())["patterns"])
    matcher = ahocorasick.Automaton()
    for pattern in patterns:
        matcher.add_word(pattern, True)
    matcher.make_automaton()
    return matcher
