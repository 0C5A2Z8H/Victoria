import json
import math

import numpy as np
import pytest
from tokenizers import Tokenizer

from scripts.run_all_benchmarks import MODELS, TASKS, bpb, completed, metric


def test_matrix_and_group_metric():
    assert len(MODELS) == 14 and len(TASKS) == 12
    assert (
        metric("piqa", {"results": {"piqa": {"acc,none": 0.4, "acc_norm,none": 0.7}}})
        == 0.7
    )
    assert metric("mmlu", {"groups": {"mmlu": {"acc,none": 0.6}}, "results": {}}) == 0.6
    assert (
        metric("wikitext", {"results": {"wikitext": {"word_perplexity,none": 34.0}}})
        == 34.0
    )
    assert not completed({"value": float("nan"), "signature": "s"}, "s")
    assert not completed({"value": 1, "signature": "other"}, "s")


def test_bpb_counts_every_document_byte_with_native_tokenizer(tmp_path):
    import hashlib

    from src.tokenizer.train_tokenizer import train

    docs = [" a\nb  ", "中文🙂"]
    tok_path = tmp_path / "tok"
    tok = train(docs, tok_path, 300)
    tokens = [
        i for text in docs for i in [*tok.encode(text, add_special_tokens=False), 0]
    ]
    total = sum(len(text.encode()) for text in docs)
    np.asarray(tokens, dtype="<u2").tofile(tmp_path / "0.bin")
    signature = hashlib.sha256((tok_path / "tokenizer.json").read_bytes()).hexdigest()
    manifest = {
        "tokenizer": signature,
        "shards": [
            {"file": "0.bin", "tokens": len(tokens), "bytes": total, "documents": 2}
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    class LM:
        def loglikelihood_rolling(self, requests):
            assert [r.args[0] for r in requests] == docs
            return [-2.0, -3.0]

    result = bpb(
        LM(), tmp_path, Tokenizer.from_file(str(tok_path / "tokenizer.json")), signature
    )
    assert result["value"] == pytest.approx(5 / total / math.log(2))
    assert result["bytes"] == total and result["documents"] == 2


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], "1"),
        (["--device", "cuda"], "auto"),
        (["--batch-size", "auto"], "auto"),
        (["--device", "cuda", "--batch-size", "3"], "3"),
    ],
)
def test_harness_batch_size(flags, expected):
    from scripts.run_all_benchmarks import parse_args

    assert parse_args(flags).batch_size == expected


@pytest.mark.parametrize("value", ["0", "-3", "1.5", "bad"])
def test_harness_rejects_invalid_batch_size(value):
    from scripts.run_all_benchmarks import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--batch-size", value])


def test_auto_reuses_max_context_probe_and_preserves_length_specific_probes(
    monkeypatch,
):
    from lm_eval.models.huggingface import HFLM

    from scripts.run_all_benchmarks import load_lm, parse_args

    calls = []

    def probe(self, requests=None, pos=0):
        calls.append((requests, pos))
        return 8 if requests is None else 16

    monkeypatch.setattr(HFLM, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(HFLM, "_detect_batch_size", probe)
    args = parse_args(["--device", "cuda"])
    for _ in range(2):
        lm = load_lm("gpt2-medium", "unused", args, "unused")
        for _ in range(3):
            assert lm._detect_batch_size() == 8
        assert lm._detect_batch_size(["a", "b"], 1) == 16
    assert calls == [(None, 0), (["a", "b"], 1)] * 2
