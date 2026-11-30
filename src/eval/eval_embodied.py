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
        if key == "ordered_actions":
            continue  # Trace constraints are scored separately from final state.
        if key == "objects":
            for obj, facts in value.items():
                if any(
                    state["objects"].get(obj, {}).get(k) != v for k, v in facts.items()
                ):
                    return False
        elif state.get(key) != value:
            return False
    return True


def ordered_actions_met(scene, plan, goal):
    """Match requested milestones along the executed trace, tolerating intervening steps."""
    remaining = goal.get("ordered_actions", [])
    if not remaining:
        return True
    cursor = 0
    guarded = [i for i, event in enumerate(remaining) if event.get("first_occurrence")]

    def matches(step, event):
        return all(
            step.get(k) == v for k, v in event.items() if k != "first_occurrence"
        )

    for i, step in enumerate(plan):
        # The simulator can infer an omitted recipient. Compare the actual recipient.
        if step["action"] == "hand_over" and "receptacle" not in step:
            state = execute(scene, plan[: i + 1])
            step = dict(step, receptacle=state["objects"][step["target"]]["at"])
        if any(idx > cursor and matches(step, remaining[idx]) for idx in guarded):
            return False
        if matches(step, remaining[cursor]):
            cursor += 1
            if cursor == len(remaining):
                return True
    return False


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
            result["executable"] = (
                bool(plan)
                and goal_met(execute(scene, plan), goal)
                and ordered_actions_met(scene, plan, goal)
            )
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


ERRORS = (
    "json_syntax",
    "invalid_schema",
    "hallucinated_object",
    "closed_container",
    "single_hand_conflict",
    "missing_precondition_or_tool",
    "infeasible_task_executed",
    "incorrect_refusal",
    "goal_not_met",
    "incorrect_action_order",
)


def error_category(row, result):
    if not result["json_valid"]:
        try:
            json.loads(row["output"])
        except (ValueError, TypeError):
            return "json_syntax"
        return "invalid_schema"
    if result["refusal_correct"] or result["executable"]:
        return None
    if not row["reference"]["feasible"]:
        return "infeasible_task_executed"
    answer = json.loads(row["output"])
    if not answer["feasible"]:
        return "incorrect_refusal"
    state = row["scene"]
    for i, step in enumerate(answer["plan"]):
        try:
            state = execute(row["scene"], answer["plan"][: i + 1])
        except (KeyError, TypeError, ValueError) as exc:
            objects = state["objects"]
            names = [step["target"]]
            if "receptacle" in step:
                names.append(step["receptacle"])
            if any(name not in objects for name in names):
                return "hallucinated_object"
            dest = objects.get(step.get("receptacle"), {})
            if "is closed" in str(exc) or (
                step["action"] == "place_on"
                and dest.get("container")
                and not dest.get("open")
            ):
                return "closed_container"
            if step["action"] == "pick_up" and state.get("held") is not None:
                return "single_hand_conflict"
            return "missing_precondition_or_tool"
    if goal_met(state, row["goal_state"]) and not ordered_actions_met(
        row["scene"], answer["plan"], row["goal_state"]
    ):
        return "incorrect_action_order"
    return "goal_not_met"


def batch_report(samples, predict=None):
    rows, cases = [], {}
    errors = dict.fromkeys(ERRORS, 0)
    for sample in samples:
        row = dict(sample)
        if predict is not None:
            row["output"] = predict(row)
        result = score(row["scene"], row["output"], row["reference"], row["goal_state"])
        category = error_category(row, result)
        if category:
            errors[category] += 1
        lang = row.get("language", row.get("lang", "unknown"))
        group = (lang, category or "success")
        if group not in cases:
            cases[group] = {
                "language": lang,
                "category": group[1],
                "id": row.get("id"),
                "messages": [
                    m for m in row.get("messages", []) if m["role"] != "assistant"
                ],
                "scene": row["scene"],
                "goal_state": row["goal_state"],
                "reference": row["reference"],
                "output": row["output"],
                "scores": result,
            }
        rows.append(row)
    if not rows:
        raise ValueError("Empty embodied evaluation split")
    return {
        "count": len(rows),
        "metrics": evaluate(rows),
        "error_counts": errors,
        "cases": list(cases.values()),
    }


def main():
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(
        description="Evaluate household plans from a checkpoint or JSONL predictions"
    )
    cli.add_argument(
        "--checkpoint", help="Omit to score the output field in each input record"
    )
    cli.add_argument("--tokenizer", default="checkpoints/tokenizer")
    cli.add_argument("--device", default="cpu")
    cli.add_argument(
        "--data", type=Path, default=Path("data/processed/sft_embodied/test_500.jsonl")
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--max-new-tokens", type=int, default=768)
    args = cli.parse_args()
    predict = None
    if args.checkpoint:
        from src.inference.generate import (
            chat_prompt,
            load_model,
            load_tokenizer,
            stream_text,
        )

        model = load_model(args.checkpoint, args.device)
        tokenizer = load_tokenizer(args.tokenizer, model)

        def predict(row):
            return "".join(
                stream_text(
                    model,
                    tokenizer,
                    chat_prompt(row["messages"]),
                    max_new_tokens=args.max_new_tokens,
                )
            )

    with args.data.open() as file:
        report = batch_report(
            (json.loads(line) for line in file if line.strip()), predict
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
