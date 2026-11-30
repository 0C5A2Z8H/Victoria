"""Regression coverage for heterogeneous types across the official benchmark splits."""

from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from scripts import prewarm_eval


def test_pinned_ceval_card_and_cmmlu_csv_types(tmp_path, monkeypatch):
    files = {}
    for split, dtype in (("val", pa.int64()), ("dev", pa.int32())):
        name = f"accountant/{split}-00000-of-00001.parquet"
        files[name] = tmp_path / (split + ".parquet")
        pq.write_table(pa.table({"id": pa.array([1], type=dtype)}), files[name])
    archive = tmp_path / "cmmlu.zip"
    with ZipFile(archive, "w") as zipped:
        for split, choice in (("test", "01"), ("dev", "abc")):
            zipped.writestr(
                f"{split}/math.csv", f"Question,A,B,C,D,Answer\nOne?,{choice},x,y,z,A\n"
            )
    files["cmmlu_v1_0_1.zip"] = archive
    ceval = {
        "sha": "a" * 40,
        "siblings": [{"rfilename": n} for n in files if n.endswith(".parquet")],
        "cardData": {
            "dataset_info": [
                {
                    "config_name": "accountant",
                    "features": [{"name": "id", "dtype": "int32"}],
                }
            ]
        },
    }
    cmmlu = {"sha": "b" * 40, "siblings": [{"rfilename": "cmmlu_v1_0_1.zip"}]}
    repos = {"ceval/ceval-exam": ceval, "haonan-li/cmmlu": cmmlu}
    monkeypatch.setattr(prewarm_eval, "metadata", lambda root, kind, repo: repos[repo])
    monkeypatch.setattr(
        prewarm_eval,
        "verified_file",
        lambda root, kind, repo, rev, item: files[item["rfilename"]],
    )
    prewarm_eval.prepare_datasets(tmp_path, 1, repos)
    for path in (tmp_path / "datasets").rglob("*.arrow"):
        with pa.memory_map(str(path)) as mapped:
            table = pa.ipc.open_stream(mapped).read_all()
        if path.name.startswith("ceval"):
            assert table["id"].type == pa.int32()
        elif path.name == "cmmlu-test.arrow":
            assert table["A"].to_pylist() == ["01"]
    assert len(list((tmp_path / "datasets").rglob("*.arrow"))) == 4
