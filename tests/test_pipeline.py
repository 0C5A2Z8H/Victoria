from src.data.corpus import identity, partition
from src.tokenizer.train_tokenizer import train


def test_document_partition_ignores_equivalent_whitespace():
    assert identity("A\nＢ") == identity("A B")
    assert partition(identity("one document")) in {"A", "B", "val"}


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
    import hashlib
    import json

    import numpy as np

    from src.data.pretrain_dataset import Shards

    records = []
    for i in range(3):
        raw = np.arange(i * 3, i * 3 + 3, dtype="<u2").tobytes()
        name = f"{i}.bin"
        (tmp_path / name).write_bytes(raw)
        records.append(
            {"file": name, "tokens": 3, "sha256": hashlib.sha256(raw).hexdigest()}
        )
    (tmp_path / "manifest.json").write_text(json.dumps({"shards": records}))
    x, y = Shards(tmp_path, verify=True).window(2, 5)
    assert x.tolist() == [2, 3, 4, 5, 6]
    assert y.tolist() == [3, 4, 5, 6, 7]


def test_packing_resume_keeps_tokens_and_manifest(tmp_path, monkeypatch):
    import hashlib
    import json
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from src.data import prepare_shards as prep

    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(prep, "RAW", raw)
    monkeypatch.setattr(prep, "OUT", tmp_path / "out")
    monkeypatch.setattr(prep, "TOK", tmp_path / "tok")
    monkeypatch.setattr(prep, "SHARD", 20)
    monkeypatch.setitem(prep.CONFIG["mix"], "A", {"fineweb": 1.0})
    words = ["sample " + str(i) for i in range(40)]
    tok = train(words, prep.TOK, 320)
    db = prep.database()
    with db:
        for word in words:
            db.execute(
                "INSERT INTO docs(digest,source,split,text,bytes) VALUES(?,?,?,?,?)",
                (identity(word), "fineweb", "A", word, len(word.encode())),
            )
    prep.init_worker(str(prep.TOK / "tokenizer.json"))
    with ThreadPoolExecutor(1) as pool:
        prep.pack(db, None, "A", 20, pool)
        first = (prep.OUT / "A/00000.bin").read_bytes()
        prep.pack(db, None, "A", 65, pool)
    m = json.loads((prep.OUT / "A/manifest.json").read_text())
    assert m["shards"][0]["sha256"] == hashlib.sha256(first).hexdigest()
    joined = np.frombuffer(
        b"".join((prep.OUT / "A" / s["file"]).read_bytes() for s in m["shards"]), "<u2"
    )
    expected = [token for word in words for token in tok.encode(word) + [0]]
    assert joined.tolist() == expected[: len(joined)]
    assert len(joined) == sum(m["counts"].values()) >= 65


def test_ingest_filters_and_deduplicates_before_sampling(tmp_path, monkeypatch):
    import ahocorasick
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.data import prepare_shards as prep

    monkeypatch.setattr(prep, "RAW", tmp_path)
    path = tmp_path / "examples.parquet"
    monkeypatch.setattr(prep, "fetch", lambda source, index: path)
    docs = [
        "good educational document",
        "good educational document",
        "benchmark passage included",
        "bad educational score",
        "reserved <|im_start|>",
    ]
    pq.write_table(pa.table({"text": docs, "int_score": [5, 5, 5, 1, 5]}), path)
    matcher = ahocorasick.Automaton()
    matcher.add_word("benchmark passage", True)
    matcher.make_automaton()
    con = prep.database()
    prep.ingest(con, "fineweb", matcher)
    assert con.execute("SELECT text FROM docs").fetchall() == [(docs[0],)]
    assert con.execute(
        "SELECT file FROM cursors WHERE source='fineweb'"
    ).fetchone() == (1,)


def test_tokenizer_sample_can_be_consumed_on_trainer_thread(tmp_path, monkeypatch):
    from src.data import prepare_shards as prep

    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/tokenizer.yaml").write_text(
        "sample_bytes: 200\nen_fraction: 0.55\nzh_fraction: 0.45\nvocab_size: 300\n"
    )
    monkeypatch.setattr(prep, "RAW", tmp_path)
    monkeypatch.setattr(prep, "TOK", tmp_path / "tokenizer")
    con = prep.database()
    for source in ("fineweb", "cosmopedia", "opencsg"):
        text = source * 100
        con.execute(
            "INSERT INTO docs(digest,source,split,text,bytes) VALUES(?,?,?,?,?)",
            (identity(text), source, "A", text, len(text.encode())),
        )
    con.commit()
    prep.sample(con, None)
    assert (prep.TOK / "sample.json").is_file()
