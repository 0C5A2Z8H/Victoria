"""Measure compression on the exact same held-out text with the two tokenizers."""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerFast

from src.data.download_pretrain import RAW, write_json


def gpt2_reference():
    return AutoTokenizer.from_pretrained(
        "openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        cache_dir=RAW / "reference_tokenizer",
    )


def main():
    local = PreTrainedTokenizerFast.from_pretrained("checkpoints/tokenizer")
    baseline = gpt2_reference()
    report = {}
    for language in ("en", "zh"):
        counts = [0, 0]
        chars = byte_count = 0
        reference = Path("data/processed") / f"val_{language}" / "reference.json"
        for text in json.loads(reference.read_text()):
            chars += len(text)
            byte_count += len(text.encode())
            for index, tokenizer in enumerate([local, baseline]):
                ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
                assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text
                counts[index] += len(ids)
        report[language] = {
            "chars": chars,
            "bytes": byte_count,
            "local_tokens": counts[0],
            "gpt2_tokens": counts[1],
            "improvement": counts[1] / counts[0],
            "chars_per_token": chars / counts[0],
            "bytes_per_token": byte_count / counts[0],
        }
    report["training_sample"] = json.loads(
        Path("checkpoints/tokenizer/sample.json").read_text()
    )
    report["tokenizer_sha256"] = hashlib.sha256(
        Path("checkpoints/tokenizer/tokenizer.json").read_bytes()
    ).hexdigest()
    write_json(Path("outputs/tokenizer_metrics.json"), report)
    print(json.dumps(report, ensure_ascii=False))
    if report["zh"]["improvement"] < 2.5:
        raise RuntimeError("Chinese compression gate below 2.5x")


if __name__ == "__main__":
    main()
