import json

from src.data.prepare_embodied import SKILLS, generate_split
from src.eval.eval_embodied import score


def test_splits_have_distinct_layouts_objects_language_and_valid_plans():
    seen = {key: set() for key in ("layout", "object_pair", "template")}
    for split in ("train", "val", "test_500", "dpo_pool_4k"):
        rows = list(generate_split(split, 200, seed=17))
        assert sum(r["language"] == "en" for r in rows) == 100
        assert sum(not r["reference"]["feasible"] for r in rows) == 28
        assert len({json.dumps([r["scene"], r["goal_state"]]) for r in rows}) == 200
        assert {s["action"] for r in rows for s in r["reference"]["plan"]} == set(
            SKILLS
        )
        for key, previous in seen.items():
            current = {str(r[key]) for r in rows}
            assert current.isdisjoint(previous)
            previous.update(current)
        for row in rows:
            ref = row["reference"]
            result = score(
                row["scene"], row["messages"][-1]["content"], ref, row["goal_state"]
            )
            assert result["json_valid"]
            if ref["feasible"]:
                assert 3 <= len(ref["plan"]) <= 12 and result["executable"]
            else:
                assert result["refusal_correct"] and row["reason_category"]


def test_chinese_requests_use_chinese_object_names():
    row = next(r for r in generate_split("train", 10, seed=17) if r["language"] == "zh")
    food, _ = row["object_pair"]
    assert food not in row["instruction"]


def test_replay_excludes_general_holdout_and_rebuilds_identically(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from src.data.prepare_embodied import SPLITS, build, rows

    general = [
        {
            "messages": [
                {"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"answer {i}"},
            ]
        }
        for i in range(5)
    ]
    train = tmp_path / "general.jsonl"
    val = tmp_path / "val.jsonl"
    train.write_text("".join(json.dumps(r) + "\n" for r in general))
    val.write_text(
        json.dumps(
            {
                "messages": [
                    general[0]["messages"][0],
                    {"role": "assistant", "content": "Different answer"},
                ]
            }
        )
        + "\n"
    )
    out = tmp_path / "built"
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tokenizer))
    cfg = {
        "seed": 13,
        "output_dir": str(out),
        "tokenizer": str(tokenizer),
        "counts": dict.fromkeys(SPLITS, 12),
        "general_train": str(train),
        "general_val": str(val),
        "replay": 4,
        "max_length": 2048,
    }
    first = build(cfg)
    assert first == build(cfg)
    assert sum(first["splits"]["train"]["language"].values()) == 16
    actual = list(rows(out / "train.jsonl"))
    assert len(actual) == 16
    replay = [
        r["messages"] for r in actual if r.get("stage2_source") == "general_replay"
    ]
    assert len(replay) == 4 and general[0]["messages"] not in replay


def test_temporarily_staged_target_is_retrieved_after_slicing():
    for row in generate_split("train", 300, seed=1943):
        food = row["object_pair"][0]
        actions = [s["action"] for s in row["reference"]["plan"] if s["target"] == food]
        if actions == ["pick_up", "place_on", "slice", "pick_up", "place_on"]:
            return
    raise AssertionError("No gripper hand-off between food and knife")


def test_delayed_close_preserves_final_facts_but_violates_request():
    from src.data.embodied_sim import execute
    from src.eval.eval_embodied import goal_met

    # The original held-out tomato/pantry case exposed this error.
    row = next(
        r
        for r in generate_split("test_500", 500, seed=1943)
        if r["id"] == "30d649d50a60eb59d90d670bab1df51db46cb463ea6d0fc261dc74db2796bfdd"
    )
    ref = row["reference"]
    plan = [dict(s) for s in ref["plan"]]
    delayed = plan.pop(2)
    plan.insert(6, delayed)
    for i, s in enumerate(plan, 1):
        s["step"] = i
    assert goal_met(execute(row["scene"], plan), row["goal_state"])
    output = json.dumps(dict(ref, plan=plan))
    result = score(row["scene"], output, ref, row["goal_state"])
    assert result["json_valid"] and result["step_f1"] == 1 and not result["executable"]
    alternative = [dict(s) for s in ref["plan"]]
    alternative.insert(2, {"action": "inspect", "target": "cutting_board"})
    for i, s in enumerate(alternative, 1):
        s["step"] = i
    assert score(
        row["scene"], json.dumps(dict(ref, plan=alternative)), ref, row["goal_state"]
    )["executable"]


def test_shared_prompt_and_training_paraphrases():
    from src.data.prepare_embodied import (
        PHRASES,
        TRAIN_PHRASES,
        format_embodied_messages,
    )
    from src.inference.chat_cli import embodied_prompt
    from src.inference.generate import chat_prompt

    for key, variants in TRAIN_PHRASES.items():
        for lang in (0, 1):
            forms = {v[lang] for v in variants}
            assert 4 <= len(forms) <= 5
            assert forms.isdisjoint(v[lang] for v in PHRASES[key][1:])
    for row in generate_split("train", 12, seed=15):
        scene, instruction = row["scene"], row["instruction"]
        messages = format_embodied_messages(scene, instruction)
        assert messages == row["messages"][:-1]
        assert embodied_prompt(instruction, scene) == chat_prompt(messages)
