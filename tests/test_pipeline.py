from src.tokenizer.train_tokenizer import train


def test_byte_bpe_roundtrip_and_digits(tmp_path):
    tok = train(["中文测试 123 emoji 🙂", "bilingual words 789"] * 5, tmp_path, 300)
    for value in ["中文\n🙂𠀀", " abc 12345 ", "e\u0301"]:
        assert tok.decode(tok.encode(value, add_special_tokens=False)) == value
    assert tok.convert_tokens_to_ids("<|endoftext|>") == 0
    assert len(tok.encode("12345", add_special_tokens=False)) == 5
    from transformers import PreTrainedTokenizerFast

    from src.tokenizer.train_tokenizer import SPECIAL

    restored = PreTrainedTokenizerFast.from_pretrained(tmp_path)
    assert restored.convert_tokens_to_ids(SPECIAL) == list(range(16))
    assert restored.unk_token_id is None
    rendered = restored.apply_chat_template(
        [{"role": "user", "content": "你好"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    assert rendered == "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"


def test_cross_shard_window(tmp_path):
    import json

    import numpy as np

    from src.data.pretrain_dataset import Shards

    records = []
    for i in range(3):
        raw = np.arange(i * 3, i * 3 + 3, dtype="<u2").tobytes()
        name = f"{i}.bin"
        (tmp_path / name).write_bytes(raw)
        records.append({"file": name, "tokens": 3})
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": records}))
    x, y = Shards(tmp_path).window(2, 5)
    assert x.tolist() == [2, 3, 4, 5, 6]
    assert y.tolist() == [3, 4, 5, 6, 7]
