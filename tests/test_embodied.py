import json

from src.data.embodied_sim import execute
from src.eval.eval_embodied import score


def test_closed_container_single_gripper_and_goal():
    scene = {
        "location": "desk",
        "objects": {
            "desk": {"surface": True},
            "box": {"at": "desk", "container": True, "open": False},
            "apple": {"at": "box", "portable": True},
            "cup": {"at": "desk", "portable": True},
        },
    }
    ref = {
        "feasible": True,
        "goal": "take the apple",
        "plan": [
            {"step": 1, "action": "open", "target": "box"},
            {"step": 2, "action": "pick_up", "target": "apple"},
        ],
    }
    assert execute(scene, ref["plan"])["held"] == "apple"
    assert score(scene, json.dumps(ref), ref, {"held": "apple"})["executable"]
    for plan in (
        [{"step": 1, "action": "pick_up", "target": "apple"}],
        ref["plan"] + [{"step": 3, "action": "pick_up", "target": "cup"}],
        [],
    ):
        output = dict(ref, plan=plan)
        assert not score(scene, json.dumps(output), ref, {"held": "apple"})[
            "executable"
        ]
    assert scene["objects"]["box"]["open"] is False
    refusal = {
        "feasible": False,
        "goal": "take a banana",
        "reason": "missing banana",
        "plan": [],
    }
    assert score(scene, json.dumps(refusal), refusal, {})["refusal_correct"]
    assert not score(scene, "{", ref, {})["json_valid"]


def test_kitchen_tools_and_recipient():
    import pytest

    scene = {
        "location": "table",
        "objects": {
            "table": {"surface": True},
            "sink": {"sink": True, "surface": True},
            "knife": {"at": "table", "portable": True, "tool": "knife"},
            "apple": {"at": "sink", "portable": True, "sliceable": True},
            "tap": {"at": "sink", "switchable": True},
            "guest": {"at": "sink", "person": True},
        },
    }
    actions = [
        ("pick_up", "knife"),
        ("navigate_to", "sink"),
        ("slice", "apple"),
        ("place_on", "knife", "sink"),
        ("toggle_on", "tap"),
        ("clean", "apple"),
        ("toggle_off", "tap"),
        ("pick_up", "apple"),
        ("inspect", "apple"),
        ("hand_over", "apple", "guest"),
    ]
    plan = [
        {
            "step": i,
            "action": a[0],
            "target": a[1],
            **({"receptacle": a[2]} if len(a) > 2 else {}),
        }
        for i, a in enumerate(actions, 1)
    ]
    result = execute(scene, plan)
    assert result["held"] is None and result["objects"]["apple"]["at"] == "guest"
    assert all(result["objects"]["apple"][k] for k in ("sliced", "clean", "inspected"))
    assert result["objects"]["tap"]["on"] is False
    with pytest.raises(ValueError):
        execute(scene, [{"step": 1, "action": "slice", "target": "apple"}])
