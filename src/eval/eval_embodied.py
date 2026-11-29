"""Score JSON skill plans against scene transitions and requested goal facts."""

import json
from collections import Counter

from src.data.embodied_sim import execute


def step_f1(plan, reference):
    def steps(seq):
        return Counter((x["action"], x["target"], x.get("receptacle")) for x in seq)

    overlap = sum((steps(plan) & steps(reference)).values())
    return 2 * overlap / max(1, len(plan) + len(reference))


def goal_met(state, goal):
    for key, value in goal.items():
        if key == "objects":
            for obj, facts in value.items():
                if any(
                    state["objects"].get(obj, {}).get(k) != v for k, v in facts.items()
                ):
                    return False
        elif state.get(key) != value:
            return False
    return True


def score(scene, text, reference, goal):
    result = {
        "json_valid": False,
        "executable": False,
        "step_f1": 0.0,
        "refusal_correct": False,
    }
    try:
        answer = json.loads(text)
        if not isinstance(answer, dict) or type(answer.get("feasible")) is not bool:
            return result
        plan = answer.get("plan", [])
        if not isinstance(plan, list):
            return result
        if not answer["feasible"]:
            result["json_valid"] = (
                not plan
                and isinstance(answer.get("reason"), str)
                and bool(answer["reason"].strip())
            )
            result["refusal_correct"] = (
                result["json_valid"] and not reference["feasible"]
            )
            return result
        if (
            not isinstance(answer.get("goal"), str)
            or "plan" not in answer
            or not all(
                isinstance(s, dict)
                and type(s.get("step")) is int
                and all(isinstance(s.get(k), str) for k in ("action", "target"))
                and ("receptacle" not in s or isinstance(s["receptacle"], str))
                for s in plan
            )
        ):
            return result
        result["json_valid"] = True
        if reference["feasible"]:
            result["step_f1"] = step_f1(plan, reference["plan"])
            result["executable"] = bool(plan) and goal_met(execute(scene, plan), goal)
    except (ValueError, KeyError, TypeError):
        pass
    return result


def evaluate(samples):
    results = [
        (
            s["reference"]["feasible"],
            score(s["scene"], s["output"], s["reference"], s["goal_state"]),
        )
        for s in samples
    ]

    def mean(key, feasible=None):
        values = [
            row[key] for flag, row in results if feasible is None or flag == feasible
        ]
        return sum(values) / len(values) if values else None

    return {
        "json_valid": mean("json_valid"),
        "executable": mean("executable", True),
        "step_f1": mean("step_f1", True),
        "refusal_correct": mean("refusal_correct", False),
    }
