import json

from src.eval.eval_embodied import ERRORS, batch_report


def test_error_categories_and_bilingual_cases():
    scene = {
        "objects": {
            "table": {},
            "cup": {"at": "table", "portable": True},
            "jar": {"at": "table", "container": True},
            "fruit": {"at": "jar"},
            "ball": {"at": "table", "portable": True},
        },
        "location": "table",
    }

    def step(i, action, target):
        return {"step": i, "action": action, "target": target}

    good = {
        "feasible": True,
        "goal": "inspect cup",
        "plan": [step(1, "inspect", "cup")],
    }
    refuse = {"feasible": False, "reason": "missing", "plan": []}
    base = {
        "reference": good,
        "scene": scene,
        "goal_state": {"objects": {"cup": {"inspected": True}}},
    }

    def answer(plan):
        return json.dumps(dict(good, plan=plan))

    outputs = [
        "{",
        "{}",
        answer([step(1, "inspect", "absent")]),
        answer([step(1, "inspect", "fruit")]),
        answer([step(1, "pick_up", "cup"), step(2, "pick_up", "ball")]),
        answer([step(1, "slice", "cup")]),
        json.dumps(good),
        json.dumps(refuse),
        answer([]),
    ]
    rows = [dict(base, output=text, language="en") for text in outputs]
    rows[6]["reference"] = refuse
    ordered = [step(1, "inspect", "cup"), step(2, "inspect", "ball")]
    rows.append(
        dict(
            base,
            reference=dict(good, plan=ordered),
            goal_state={
                "objects": {"cup": {"inspected": True}, "ball": {"inspected": True}},
                "ordered_actions": [
                    {"action": "inspect", "target": "cup"},
                    {"action": "inspect", "target": "ball"},
                ],
            },
            output=answer([step(1, "inspect", "ball"), step(2, "inspect", "cup")]),
            language="en",
        )
    )
    rows.append(dict(base, output=json.dumps(good), language="zh"))
    report = batch_report(rows)
    assert report["count"] == 11
    assert report["error_counts"] == dict.fromkeys(ERRORS, 1)
    assert report["cases"][-1]["category"] == "success"
    assert report["metrics"]["executable"] == 1 / 10
