"""Terminal continuation, ChatML conversation and household plan execution."""

import argparse
import json
import sys
from pathlib import Path

from src.data.embodied_sim import execute
from src.inference.generate import chat_prompt, load_model, load_tokenizer, stream_text


def embodied_prompt(instruction, scene):
    return chat_prompt(
        [
            {
                "role": "system",
                "content": 'Plan household actions. Return JSON {"feasible":true,"goal":"...","plan":[{"step":1,"action":"...","target":"..."}]} or {"feasible":false,"reason":"...","plan":[]}. Use scene object names.',
            },
            {
                "role": "user",
                "content": json.dumps(scene, ensure_ascii=False) + "\n" + instruction,
            },
        ]
    )


def plan_trace(text, scene, partial=False):
    """Show completed JSON steps even while the enclosing answer is streaming."""
    try:
        answer = json.loads(text)
    except ValueError as exc:
        if not partial:
            return [(str(exc), "error")]
        import re

        match = re.search(r'"plan"\s*:\s*\[', text)
        if not match:
            return []
        rest, plan = text[match.end() :].lstrip(), []
        while rest.startswith("{"):
            try:
                step, end = json.JSONDecoder().raw_decode(rest)
            except ValueError:
                break
            plan.append(step)
            rest = rest[end:].lstrip()
            if not rest.startswith(","):
                break
            rest = rest[1:].lstrip()
    else:
        if not isinstance(answer, dict) or type(answer.get("feasible")) is not bool:
            return [("Expected an object with boolean feasible", "error")]
        if not answer["feasible"]:
            reason = answer.get("reason")
            if (
                isinstance(reason, str)
                and reason.strip()
                and answer.get("plan", []) == []
            ):
                return [(reason, "refusal")]
            return [("Invalid refusal", "error")]
        plan = answer.get("plan")
        if (
            not isinstance(plan, list)
            or not plan
            or not isinstance(answer.get("goal"), str)
        ):
            return [("Expected a goal and a nonempty plan", "error")]
    trace = []
    for i, step in enumerate(plan):
        label = json.dumps(step, ensure_ascii=False)
        try:
            execute(scene, plan[: i + 1])
        except (ValueError, TypeError, KeyError) as exc:
            trace.append((f"{label} — {exc}\n", "error"))
            break
        trace.append((label + "\n", "valid"))
    return trace


def print_stream(chunks, scene=None):
    answer = ""
    shown = 0
    for chunk in chunks:
        answer += chunk
        print(chunk, end="", flush=True)
        if scene is not None and "}" in chunk:
            trace = plan_trace(answer, scene, partial=True)
            for label, status in trace[shown:]:
                print(status, label.rstrip(), file=sys.stderr, flush=True)
            shown = len(trace)
    print()
    if scene is not None:
        trace = plan_trace(answer, scene)
        for label, status in trace:
            if status == "error":
                print(status, label.rstrip(), file=sys.stderr)
                break
        else:
            for label, status in trace[shown:]:
                print(status, label.rstrip(), file=sys.stderr)
    return answer


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", required=True)
    cli.add_argument("--tokenizer", default="checkpoints/tokenizer")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--mode", choices=("base", "chat", "embodied"), default="chat")
    cli.add_argument("--scene", type=Path, help="Scene JSON for embodied mode")
    cli.add_argument("--temperature", type=float, default=0.0)
    cli.add_argument("--max-new-tokens", type=int, default=512)
    args = cli.parse_args()
    scene = json.loads(args.scene.read_text()) if args.scene else None
    model = load_model(args.checkpoint, args.device)
    tokenizer = load_tokenizer(args.tokenizer, model)
    history = []
    print("Commands: /base, /chat, /embodied, /reset, /quit")
    while True:
        try:
            user = input(f"{args.mode}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user == "/quit":
            break
        if user in ("/reset", "/base", "/chat", "/embodied"):
            if user != "/reset":
                args.mode = user[1:]
            history.clear()
            continue
        if not user:
            continue
        if args.mode == "embodied":
            if scene is None:
                print("Supply --scene path/to/scene.json for embodied planning")
                continue
            prompt = embodied_prompt(user, scene)
        elif args.mode == "chat":
            prompt = chat_prompt(history + [{"role": "user", "content": user}])
        else:
            prompt = user
        try:
            chunks = stream_text(
                model,
                tokenizer,
                prompt,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
            )
            answer = print_stream(chunks, scene if args.mode == "embodied" else None)
        except ValueError as exc:
            print(exc)
            continue
        if args.mode == "chat":
            history.extend(
                [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": answer},
                ]
            )


if __name__ == "__main__":
    main()
