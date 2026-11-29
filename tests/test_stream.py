"""File-boundary resume must preserve training tokens and curriculum ownership."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from src.data import prepare_shards as stream
from src.tokenizer.train_tokenizer import train


def test_resume_at_source_file_boundary(tmp_path, monkeypatch):
    filter_loads = []
    monkeypatch.setattr(stream, "load_filter", lambda: filter_loads.append("B"))
    monkeypatch.setattr(stream, "OUT", tmp_path / "processed")
    monkeypatch.setitem(stream.CONFIG["mix"], "A", {"fineweb": 1})
    monkeypatch.setitem(stream.CONFIG["mix"], "B", {"fineweb": 1})
    train(["hello world!"] * 10, tmp_path / "tok", 300)
    encoder = Tokenizer.from_file(str(tmp_path / "tok/tokenizer.json"))
    files = []
    for i in range(5):
        file = tmp_path / f"{i}.parquet"
        pq.write_table(
            pa.table({"text": [f"doc {i} content"] * 5, "int_score": [5] * 5}), file
        )
        files.append(file)
    monkeypatch.setattr(stream, "catalog", lambda _: {"files": files})
    monkeypatch.setattr(stream, "fetch", lambda _, i, **kwargs: files[i])
    stream.append("A", 10, encoder, "tokenizer")
    original = stream.state("A", "tokenizer")
    stream.append("A", 10, encoder, "tokenizer")
    assert original == stream.state("A", "tokenizer") and not filter_loads
    stream.append("B", 10, encoder, "tokenizer")
    assert filter_loads == ["B"]
    b = stream.state("B", "tokenizer")
    data = np.fromfile(stream.OUT / "B" / b["shards"][0]["file"], dtype="<u2")
    assert "doc 1 content" in encoder.decode(data.tolist())
    assert b["next_file"]["fineweb"] == 2
    stream.append("A", original["counts"]["fineweb"] + 5, encoder, "tokenizer")
    assert stream.state("A", "tokenizer")["next_file"]["fineweb"] == 3


def test_stream_filtering_and_holdout(tmp_path):
    file = tmp_path / "source.parquet"
    pq.write_table(
        pa.table({"text": ["aba", "held out", "higher"], "int_score": [3, 4, 5]}), file
    )
    assert list(stream.documents(file, "fineweb", "A", heldout={"held out"})) == [
        ["aba", "higher"]
    ]
    assert list(stream.documents(file, "fineweb", "B", heldout={"held out"})) == [
        ["higher"]
    ]
