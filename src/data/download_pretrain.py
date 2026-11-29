"""Resolve pinned Parquet inputs, resume downloads and verify their LFS SHA256."""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import requests
import yaml
from huggingface_hub import HfApi

RAW = Path("data/raw")
CONFIG = yaml.safe_load(Path("configs/datasets.yaml").read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def catalog(name):
    spec = CONFIG["sources"][name]
    path = RAW / name / "catalog.json"
    if path.exists():
        result = json.loads(path.read_text())
        if result["revision"].startswith(spec["revision"]):
            return result
    api = HfApi()
    sha = api.dataset_info(spec["repo"]).sha
    if not sha.startswith(spec["revision"]):
        sha = api.dataset_info(spec["repo"], revision=spec["revision"]).sha
    entries = api.list_repo_tree(
        spec["repo"],
        path_in_repo=spec["prefix"].rstrip("/"),
        revision=sha,
        repo_type="dataset",
    )
    files = [
        {"path": entry.path, "size": entry.size, "sha256": entry.lfs.sha256}
        for entry in entries
        if entry.path.endswith(".parquet")
    ]
    if not files:
        raise ValueError(f"No parquet files for {name}")
    files.sort(key=lambda x: x["path"])
    random.Random(CONFIG["seed"]).shuffle(files)
    result = {"repo": spec["repo"], "revision": sha, "files": files}
    write_json(path, result)
    return result


def fetch(name, index, *, temporary=False):
    info = catalog(name)
    item = info["files"][index]
    path = RAW / name / Path(item["path"]).name
    if path.exists() and path.stat().st_size == item["size"]:
        return path
    if temporary:
        path = RAW / "stream-cache" / name / path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size == item["size"]:
            return path
    partial = path.with_suffix(".part")
    repo, rev, file = info["repo"], info["revision"], item["path"]
    urls = [
        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}",
        f"https://modelscope.cn/datasets/{repo}/resolve/master/{file}",
    ]
    # Both mirrors must match the pinned Hugging Face LFS object.
    if os.environ.get("PRETRAIN_PARQUET_MIRROR") == "modelscope":
        urls.reverse()
    for attempt in range(6):
        offset = partial.stat().st_size if partial.exists() else 0
        started = time.monotonic()
        url = urls[attempt % 2]
        try:
            if offset != item["size"]:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={offset}-"},
                    params={"download": "true", "attempt": attempt},
                    timeout=(12, 90),
                    stream=True,
                ) as response:
                    response.raise_for_status()
                    if response.status_code == 206:
                        if not response.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise ValueError("Range mismatch")
                    else:
                        offset = 0
                    with partial.open("ab" if offset else "wb") as handle:
                        for chunk in response.iter_content(4 * 1024**2):
                            handle.write(chunk)
            with partial.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != item["sha256"]:
                if partial.stat().st_size >= item["size"]:
                    partial.unlink()
                raise ValueError("Incomplete or invalid Parquet digest")
            partial.replace(path)
            print(
                json.dumps(
                    {
                        "source": name,
                        "file": file,
                        "mirror": url.split("/")[2],
                        "downloaded_bytes": item["size"] - offset,
                        "seconds": time.monotonic() - started,
                        "retry": attempt,
                    }
                ),
                flush=True,
            )
            return path
        except (requests.RequestException, ValueError) as exc:
            print(f"{name} attempt {attempt + 1}: {type(exc).__name__}", flush=True)
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def measure_ranges():
    """Measure short ranged transfers separately from full file download rates."""
    probes = {}
    for name in CONFIG["sources"]:
        info = catalog(name)
        item = info["files"][0]
        size = min(8 * 1024**2, item["size"])
        url = f"https://huggingface.co/datasets/{info['repo']}/resolve/{info['revision']}/{item['path']}"
        started = time.monotonic()
        with requests.get(
            url,
            headers={"Range": f"bytes=0-{size - 1}"},
            params={"range_probe": size},
            stream=True,
            timeout=(12, 60),
        ) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise ValueError(f"Range request not honored for {name}")
            payload = response.raw.read(size)
        if len(payload) != size or not payload.startswith(b"PAR1"):
            raise ValueError(f"Invalid ranged Parquet sample for {name}")
        probes[name] = {
            "bytes": size,
            "MB_s": size / (time.monotonic() - started) / 1e6,
        }
    write_json(RAW / "range_rates.json", probes)


if __name__ == "__main__":
    measure_ranges()
