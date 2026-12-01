"""Generate and verify bilingual household tasks with disjoint compositional splits."""

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import yaml
from tokenizers import Tokenizer

from src.data.decontaminate import normalize
from src.data.embodied_prompt import (
    BOX,
    CHINESE,
    DEVICES,
    FOOD,
    PERSON,
    SKILLS,  # noqa: F401 - also exposed for existing dataset consumers
    SURFACE,
    compact,
    format_embodied_messages,
)
from src.data.embodied_sim import execute
from src.eval.eval_embodied import goal_met, score

SPLITS = ("train", "val", "test_500", "dpo_pool_4k")
ROOMS = ("kitchen", "living_room", "study", "bedroom")
LAYOUTS = list(itertools.permutations(ROOMS))
TOOLS = ["paring_knife", "kitchen_knife", "utility_knife", "chef_knife"]


# Every column expresses the same subgoal using split-specific syntax and vocabulary.
PHRASES = {
    "unpack": [
        (
            "Take {f} out of {b} and shut it before preparing the food",
            "从{b}里取出{f}，备菜前先把柜门关好",
        ),
        (
            "Please empty {f} out of {b} and secure the lid",
            "请从{b}中取走{f}，合上盖子后再进行下一步",
        ),
        (
            "I need {f} unpacked and {b} closed before any cutting",
            "请先拿出{f}并关闭{b}，然后再动刀",
        ),
        ("Remove {f} from storage and leave {b} shut", "请将{f}取出，并把{b}关严"),
    ],
    "move": [
        ("Put {f} on {d}", "把{f}放到{d}上"),
        ("Could you bring {f} over to {d}", "能把{f}送到{d}上吗"),
        ("I'd like to find {f} resting on {d}", "我希望在{d}上看到{f}"),
        ("Leave {f} on top of {d} for later", "请将{f}搁在{d}上备用"),
    ],
    "give": [
        ("Give {f} to {p}", "把{f}交给{p}"),
        ("Would you fetch {f} for {p} and hand it to them", "劳驾取来{f}递给{p}"),
        ("Make sure {p} receives {f} in person", "请确保{p}本人收到{f}"),
        ("Deliver {f} directly into the hands of {p}", "请亲手将{f}送至{p}手中"),
    ],
    "wash": [
        ("Wash {f} in the sink", "在水槽里清洗{f}"),
        ("Please rinse {f} at the sink", "麻烦去水槽把{f}冲干净"),
        ("I need {f} cleaned with water", "我需要用水洗净的{f}"),
        ("Use the sink to get {f} clean", "请利用水槽洗好{f}"),
    ],
    "cut": [
        ("Slice {f} with a knife", "用刀切开{f}"),
        ("Could you cut {f} into slices", "可以帮忙将{f}切片吗"),
        ("I need {f} ready in slices", "我想要切成片的{f}"),
        ("Prepare sliced {f} using a blade", "请持刀把{f}处理成片状"),
    ],
    "check": [
        ("Inspect {f}", "检查{f}"),
        ("Take a close look at {f}", "仔细看看{f}"),
        ("Examine the condition of {f}", "查看一下{f}的状况"),
        ("Look {f} over carefully", "请认真查验{f}"),
    ],
    "on": [
        ("Switch on {a}", "打开{a}"),
        ("Please power up {a}", "请给{a}通电"),
        ("I want {a} running", "我希望{a}处于运行状态"),
        ("Leave {a} switched on", "请让{a}保持开启"),
    ],
    "off": [
        ("Switch off {a}", "关掉{a}"),
        ("Please shut down {a}", "麻烦关闭{a}"),
        ("I want {a} powered down", "我希望{a}停止运转"),
        ("Leave {a} switched off", "请让{a}保持关闭"),
    ],
    "shut": [
        ("Close {b} again once finished", "完成后再关上{b}"),
        ("Remember to shut {b} behind you", "取完东西记得合上{b}"),
        ("At the end I need {b} closed", "最后请确保{b}已经关好"),
        ("Return {b} to its closed position", "请把{b}恢复到闭合状态"),
    ],
}


TRAIN_PHRASES = {
    "unpack": [
        (
            "Retrieve {f} from {b} and close the door before food prep",
            "取出{b}里的{f}，关好门再备菜",
        ),
        (
            "Before starting prep, remove {f} and close {b}",
            "先拿出{f}，合上{b}才开始处理食材",
        ),
        (
            "Get {f} out and leave {b} closed before you start cutting",
            "切之前，把{f}拿出来并关严{b}",
        ),
    ],
    "move": [
        ("Set {f} down on {d}", "将{f}搁到{d}上"),
        ("Carry {f} to {d} and put it there", "把{f}运到{d}上放好"),
        ("Use {d} as the resting place for {f}", "请把{d}当作{f}的放置处"),
    ],
    "give": [
        ("Pass {f} to {p}", "把{f}递到{p}手里"),
        ("Hand {p} the {f}", "请给{p}送去{f}并交给本人"),
        ("Take {f} to {p} and hand it over", "让{p}接过{f}"),
    ],
    "wash": [
        ("Get {f} rinsed at the sink", "把{f}拿到水槽冲洗"),
        ("Use water to wash off {f}", "用水把{f}洗净"),
        ("Clean {f} under the tap", "到水龙头下洗一洗{f}"),
    ],
    "cut": [
        ("Cut {f} with the knife", "拿刀把{f}切好"),
        ("Make slices of {f}", "将{f}改刀切片"),
        ("Use a knife to slice up {f}", "请把{f}用刀切成片"),
    ],
    "check": [
        ("Check over {f}", "查验一下{f}"),
        ("Examine {f} closely", "请仔细检查{f}"),
        ("Have a look at the state of {f}", "看看{f}的状态如何"),
    ],
    "on": [
        ("Turn {a} on", "把{a}开启"),
        ("Start up {a}", "启动一下{a}"),
        ("Activate {a}", "让{a}运转起来"),
    ],
    "off": [
        ("Turn {a} off", "把{a}关闭"),
        ("Stop {a} from running", "让{a}停止工作"),
        ("Power down {a}", "请切断{a}的电源"),
    ],
    "shut": [
        ("Finally shut {b}", "末了把{b}合上"),
        ("Finish by closing {b}", "收尾时关好{b}"),
        ("Once done, leave {b} closed", "办完后记得关严{b}"),
    ],
}
for clause, variants in TRAIN_PHRASES.items():
    variants.insert(0, PHRASES[clause][0])


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def make_task(split, language, reason, rng):
    column = SPLITS.index(split)
    source, dest, recipient, tool_room = layout = rng.choice(LAYOUTS[column::4])
    # Every noun appears in every partition, but a food/container pair belongs to only one.
    fi = rng.randrange(len(FOOD))
    bi = rng.choice([i for i in range(len(BOX)) if (fi + i) % 4 == column])
    f, b = FOOD[fi], BOX[bi]
    p, d, knife, a = (rng.choice(items) for items in (PERSON, SURFACE, TOOLS, DEVICES))
    switch = rng.choice(("on", "off"))
    kind = rng.choice(("move", "give", "wash", "cut", "prep", "check", "on", "off"))
    if reason in ("missing_tool", "physical_attribute"):
        kind = "cut"
    elif reason == "missing_destination":
        kind = rng.choice(("move", "give"))

    opened = rng.choice((False, True))
    holding = rng.choice((None, "mug"))
    scene = {"location": rng.choice(ROOMS), "held": holding}
    objects = scene["objects"] = {room: {"surface": True} for room in ROOMS}
    objects.update(
        {
            b: {"at": source, "container": True, "open": opened},
            f: {"at": b, "portable": True, "sliceable": True},
            d: {"at": dest, "surface": True},
            p: {"at": recipient, "person": True},
            knife: {"at": tool_room, "portable": True, "tool": "knife"},
            "sink": {"room": "kitchen", "surface": True, "sink": True},
            a: {"at": rng.choice(ROOMS), "on": switch == "off", "switchable": True},
            "mug": {"portable": True},
        }
    )
    if not holding:
        objects["mug"]["at"] = rng.choice(ROOMS)
    if kind in ("on", "off"):
        switch = kind
        objects[a]["on"] = kind == "off"
    goal = {}
    plan = []
    clauses = []
    here = scene["location"]

    def step(action, target, receptacle=None):
        entry = {"step": len(plan) + 1, "action": action, "target": target}
        if receptacle:
            entry["receptacle"] = receptacle
        plan.append(entry)

    def walk(station):
        nonlocal here
        if here != station:
            step("navigate_to", station)
            here = station

    def want(key, **facts):
        goal.setdefault(key, {}).update(facts)

    if holding and kind in ("move", "give", "wash", "cut", "prep"):
        step("place_on", holding, here)
    if kind == "cut":
        walk(tool_room)
        step("pick_up", knife)
    walk(source)
    if not opened:
        step("open", b)
    if kind == "prep":
        objects["cutting_board"] = {"at": source, "surface": True}
        clauses.extend(("unpack", "cut", "move"))
        step("pick_up", f)
        step("place_on", f, "cutting_board")
        step("close", b)
        walk(tool_room)
        step("pick_up", knife)
        walk(source)
        step("slice", f)
        step("place_on", knife, "cutting_board")
        step("pick_up", f)
        walk(dest)
        step("place_on", f, d)
        want(f, at=d, sliced=True)
        want(b, open=False)
    elif kind in ("move", "give", "wash"):
        step("pick_up", f)
        if kind == "wash":
            clauses.append("wash")
            walk("sink")
            step("clean", f)
            want(f, clean=True)
        destination = kind if kind != "wash" else rng.choice(("move", "give"))
        clauses.append(destination)
        walk(dest if destination == "move" else recipient)
        end = d if destination == "move" else p
        step("place_on" if destination == "move" else "hand_over", f, end)
        want(f, at=end)
    else:
        clauses.append("cut" if kind == "cut" else "check")
        action = "slice" if kind == "cut" else "inspect"
        step(action, f)
        want(f, **{"sliced" if kind == "cut" else "inspected": True})

    if kind in ("on", "off") or rng.random() < 0.32:
        clauses.append(switch)
        walk(objects[a]["at"])
        step("toggle_" + switch, a)
        want(a, on=switch == "on")
    if len(plan) < 3 or (kind != "prep" and len(plan) <= 10 and rng.random() < 0.5):
        if kind == "check" and len(plan) == 1:
            # A second explicit subgoal gives naturally short plans enough substance.
            clauses.append(switch)
            walk(objects[a]["at"])
            step("toggle_" + switch, a)
            want(a, on=switch == "on")
        clauses.append("shut")
        walk(source)
        step("close", b)
        want(b, open=False)

    if not 3 <= len(plan) <= 12:
        return None
    terms = {"f": f, "b": b, "d": d, "p": p, "a": a}
    lang = int(language == "zh")
    if lang:
        terms = {key: CHINESE[name] for key, name in terms.items()}
    forms = [PHRASES[c][column][lang] for c in clauses]
    if split == "train":
        wording = random.Random(digest([scene, clauses, language]))
        forms = [wording.choice(TRAIN_PHRASES[c])[lang] for c in clauses]
    phrases = [form.format(**terms) for form in forms]
    instruction = ("，然后" if lang else ", then ").join(phrases) + (
        "。" if lang else "."
    )
    reason_text = None
    if reason == "missing_target":
        del objects[f]
        reason_text = (f"There is no {f} in this scene.", f"场景中没有{CHINESE[f]}。")
    elif reason == "missing_tool":
        del objects[knife]
        reason_text = ("There is no knife for slicing.", "场景中没有可用于切片的刀。")
    elif reason == "physical_attribute":
        objects[f]["sliceable"] = False
        reason_text = (f"{f} cannot be sliced.", f"{CHINESE[f]}不具备可切片属性。")
    elif reason == "missing_destination":
        if kind == "give":
            del objects[p]
            reason_text = (f"{p} is absent.", f"接收人{CHINESE[p]}不在场。")
        else:
            objects[d]["surface"] = False
            reason_text = (
                f"{d} cannot receive objects.",
                f"{CHINESE[d]}无法承放物体。",
            )

    # Only requested events constrain order. Navigation, gripper staging and tool
    # selection can vary independently of the reference route.
    cut = {"action": "slice", "target": f}
    if "unpack" in clauses:
        cut["first_occurrence"] = True  # "before any cutting"
    events = {
        "unpack": [
            {"action": "pick_up", "target": f},
            {"action": "close", "target": b},
        ],
        "cut": [cut],
        "wash": [{"action": "clean", "target": f}],
        "move": [{"action": "place_on", "target": f, "receptacle": d}],
        "give": [{"action": "hand_over", "target": f, "receptacle": p}],
        "check": [{"action": "inspect", "target": f}],
        "on": [{"action": "toggle_on", "target": a}],
        "off": [{"action": "toggle_off", "target": a}],
        "shut": [{"action": "close", "target": b}],
    }
    goal_state = {
        "objects": goal,
        "ordered_actions": [event for c in clauses for event in events[c]],
    }
    if reason:
        try:
            execute(scene, plan)
        except (ValueError, KeyError):
            pass
        else:
            raise ValueError("Missing refusal witness")
        ref = {"feasible": False, "reason": reason_text[lang], "plan": []}
    else:
        ref = {"feasible": True, "goal": instruction, "plan": plan}
    state = execute(scene, ref["plan"])
    if goal_met(state, goal_state) != ref["feasible"]:
        raise ValueError("Invalid goal transition")
    result = score(scene, compact(ref), ref, goal_state)
    if not (
        result["json_valid"]
        and (
            result["refusal_correct"]
            or (result["executable"] and result["step_f1"] == 1)
        )
    ):
        raise ValueError("Reference failed evaluator")
    messages = format_embodied_messages(scene, instruction, language)
    messages.append({"role": "assistant", "content": compact(ref)})
    return {
        "source": "embodied",
        "language": language,
        "scene": scene,
        "instruction": instruction,
        "goal_state": goal_state,
        "reference": ref,
        "messages": messages,
        "layout": layout,
        "object_pair": [f, b],
        "template": forms,
        "reason_category": reason,
    }


def generate_split(split, count, seed):
    rng = random.Random(seed + SPLITS.index(split))
    failures = [
        "missing_target",
        "missing_tool",
        "physical_attribute",
        "missing_destination",
    ]
    refused = [failures[i % 4] for i in range(round(count * 0.14))]
    reasons = refused + [None] * (count - len(refused))
    rng.shuffle(reasons)
    seen = set()
    for i, reason in enumerate(reasons):
        while True:
            row = make_task(split, ("en", "zh")[i % 2], reason, rng)
            if row:
                key = digest([row["scene"], {"objects": row["goal_state"]["objects"]}])
                if key not in seen:
                    break
        seen.add(key)
        yield dict(row, id=key)


def message_text(messages):
    return "".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    )


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def prompt_key(row):
    first = next(m["content"] for m in row["messages"] if m["role"] == "user")
    return hashlib.sha256(normalize(first).encode()).digest()


def length_summary(lengths):
    ordered = sorted(lengths)
    return {
        **{f"p{p}": ordered[round((len(ordered) - 1) * p / 100)] for p in (50, 95, 99)},
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(ordered) / len(ordered),
    }


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(cfg, synthetic_only=False):
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(cfg["tokenizer"])
    synthetic = out / ".train.embodied.jsonl"
    metadata = out / ".synthetic.json"
    token_sha = file_hash(cfg["tokenizer"])
    signature = digest(
        [
            file_hash(__file__),
            file_hash(Path(__file__).with_name("embodied_prompt.py")),
            token_sha,
            cfg["seed"],
            cfg["counts"],
            cfg["max_length"],
        ]
    )
    cache = json.loads(metadata.read_text()) if metadata.is_file() else {}
    lengths = []
    report = {}
    heldout = set()
    all_seen = set()
    for split in SPLITS:
        dest = synthetic if split == "train" else out / (split + ".jsonl")
        cached = cache.get("splits", {}).get(split, {})
        usable = (
            cache.get("signature") == signature
            and dest.exists()
            and cached.get("sha256") == file_hash(dest)
        )
        count = cfg["counts"][split]
        lang, refusal, actions, steps = (Counter() for _ in range(4))
        token_lengths = []
        temporary = dest.with_suffix(".tmp")
        stream = None if usable else temporary.open("w")
        try:
            data = rows(dest) if usable else generate_split(split, count, cfg["seed"])
            for row in data:
                if row["id"] in all_seen:
                    raise ValueError("Duplicated scene and goal across partitions")
                all_seen.add(row["id"])
                if split != "train":
                    heldout.add(prompt_key(row))
                if not usable:
                    row["tokens"] = len(
                        tokenizer.encode(message_text(row["messages"])).ids
                    )
                    if row["tokens"] > cfg["max_length"]:
                        raise ValueError("Overlength embodied conversation")
                    stream.write(compact(row) + "\n")
                token_lengths.append(row["tokens"])
                lang[row["language"]] += 1
                if row["reason_category"]:
                    refusal[row["reason_category"]] += 1
                else:
                    plan = row["reference"]["plan"]
                    actions.update(s["action"] for s in plan)
                    steps[len(plan)] += 1
        finally:
            if stream:
                stream.close()
        if len(token_lengths) != count:
            raise ValueError(f"Wrong count for {split}")
        if not usable:
            temporary.replace(dest)
        report[split] = {
            "rows": count,
            "language": dict(lang),
            "refusals": dict(refusal),
            "skills": dict(actions),
            "plan_lengths": dict(steps),
            "token_lengths": length_summary(token_lengths),
            "validated": count,
            "sha256": file_hash(dest),
        }
        if split == "train":
            lengths = token_lengths
    cache = {"signature": signature, "splits": report}
    temporary = metadata.with_suffix(".tmp")
    temporary.write_text(json.dumps(cache, indent=2))
    temporary.replace(metadata)
    if synthetic_only:
        return cache
    general_train, general_val = map(Path, (cfg["general_train"], cfg["general_val"]))
    excluded = heldout | {prompt_key(r) for r in rows(general_val)}
    replay_count = cfg["replay"]
    rng = random.Random(cfg["seed"])
    # Stage 1 train is already deduplicated. Reservoir sampling gives each row equal chance.
    replay = []
    eligible = 0
    for r in rows(general_train):
        if prompt_key(r) in excluded:
            continue
        eligible += 1
        if len(replay) < replay_count:
            replay.append(r)
        else:
            slot = rng.randrange(eligible)
            if slot < replay_count:
                replay[slot] = r
    if len({digest(r["messages"]) for r in replay}) != replay_count:
        raise ValueError("Insufficient unique general replay rows")
    replay_languages = Counter(r.get("language", "unknown") for r in replay)
    total = cfg["counts"]["train"] + replay_count
    positions = set(rng.sample(range(total), replay_count))
    rng.shuffle(replay)
    original = iter(rows(synthetic))
    dest = out / "train.jsonl"
    temporary = dest.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for i in range(total):
            if i in positions:
                row = dict(replay.pop(), stage2_source="general_replay")
                lengths.append(len(tokenizer.encode(message_text(row["messages"])).ids))
            else:
                row = next(original)
            stream.write(compact(row) + "\n")
    if max(lengths) > cfg["max_length"]:
        raise ValueError("Overlength replay conversation")
    temporary.replace(dest)
    report["train"] = dict(
        report["train"],
        rows=total,
        embodied=cfg["counts"]["train"],
        replay=replay_count,
        language=dict(Counter(report["train"]["language"]) + replay_languages),
        embodied_language=report["train"]["language"],
        replay_language=dict(replay_languages),
        embodied_token_lengths=report["train"]["token_lengths"],
        token_lengths=length_summary(lengths),
        sha256=file_hash(dest),
    )
    manifest = {
        "seed": cfg["seed"],
        "tokenizer_sha256": token_sha,
        "replay_train_sha256": file_hash(general_train),
        "splits": report,
        "duplicate_scene_goal_pairs": 0,
        "replay_validation_overlaps": 0,
    }
    dest = out / "manifest.json"
    temporary = dest.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(dest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sft_embodied.yaml")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Prepare validated household rows before the general replay is available",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            build(yaml.safe_load(Path(args.config).read_text()), args.synthetic_only),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
