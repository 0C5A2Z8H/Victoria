"""Bilingual household planning prompts for training and interactive inference."""

import json
import re

SKILLS = (
    "navigate_to",
    "pick_up",
    "place_on",
    "open",
    "close",
    "toggle_on",
    "toggle_off",
    "slice",
    "clean",
    "hand_over",
    "inspect",
)
FOOD = [
    "apple",
    "carrot",
    "tomato",
    "cucumber",
    "pear",
    "potato",
    "radish",
    "lemon",
    "pepper",
    "onion",
    "beet",
    "turnip",
]
BOX = ["pantry", "cupboard", "locker", "trunk", "bin", "hamper", "chest", "cabinet"]
PERSON = ["Alex", "Mei", "Robin", "Sam", "Jia", "Lee", "Dana", "Kai"]
SURFACE = [
    "workbench",
    "table",
    "counter",
    "shelf",
    "cart",
    "sideboard",
    "desk",
    "stand",
]
DEVICES = ["lamp", "radio", "fan", "heater", "speaker"]

# Localized names map user requests to the simulator's object keys.
CHINESE = {
    **dict(
        zip(
            FOOD,
            [
                "苹果",
                "胡萝卜",
                "西红柿",
                "黄瓜",
                "梨",
                "土豆",
                "小萝卜",
                "柠檬",
                "甜椒",
                "洋葱",
                "甜菜",
                "芜菁",
            ],
            strict=True,
        )
    ),
    **dict(
        zip(
            BOX,
            ["食品柜", "橱柜", "储物柜", "大箱子", "收纳箱", "篮筐", "木箱", "壁柜"],
            strict=True,
        )
    ),
    **dict(
        zip(
            PERSON,
            ["亚历克斯", "小梅", "罗宾", "山姆", "小佳", "阿李", "达娜", "小凯"],
            strict=True,
        )
    ),
    **dict(
        zip(
            SURFACE,
            ["工作台", "桌子", "操作台", "架子", "推车", "餐边柜", "书桌", "置物台"],
            strict=True,
        )
    ),
    **dict(zip(DEVICES, ["灯", "收音机", "电扇", "暖风机", "音箱"], strict=True)),
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def format_embodied_messages(scene, instruction, language=None):
    if language in (None, "auto"):
        language = "zh" if re.search(r"[㐀-鿿]", instruction) else "en"
    if language not in ("en", "zh"):
        raise ValueError("Expected en, zh or auto")
    lang = language == "zh"
    system = (
        "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，"
        "不可行时给出 reason 和空 plan。技能："
        if lang
        else "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. "
        "For an impossible task give a reason and empty plan. Skills: "
    )
    glossary = {name: CHINESE[name] for name in scene["objects"] if name in CHINESE}
    context = compact(scene) + ("\n物体名称：" + compact(glossary) if lang else "")
    return [
        {
            "role": "system",
            "content": system + ", ".join(SKILLS) + "\n" + context,
        },
        {"role": "user", "content": instruction},
    ]
