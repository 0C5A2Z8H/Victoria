"""Load checksum-manifested uint16 shards and expose next-token training windows."""

import json
from pathlib import Path

import numpy as np


class Shards:
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.parts = []
        for record in self.manifest["shards"]:
            path = directory / record["file"]
            if path.stat().st_size != 2 * record["tokens"]:
                raise ValueError(f"Invalid size for {path}")
            self.parts.append(np.memmap(path, dtype="<u2", mode="r"))
        self.ends = np.cumsum([len(p) for p in self.parts])

    def window(self, start, length):
        if (
            start < 0
            or length < 1
            or not len(self.ends)
            or start + length + 1 > self.ends[-1]
        ):
            raise IndexError("Window outside corpus")
        index = int(np.searchsorted(self.ends, start, side="right"))
        offset = start - (int(self.ends[index - 1]) if index else 0)
        chunks = []
        remaining = length + 1
        while remaining:
            chunk = self.parts[index][offset : offset + remaining]
            chunks.append(chunk)
            remaining -= len(chunk)
            index += 1
            offset = 0
        tokens = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        return tokens[:-1], tokens[1:]
