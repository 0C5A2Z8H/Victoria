# Embodied-GPT 实验报告

通用评测已完成 168 / 168 个单元格。待测表示尚无对应实测产物。

## 1. 主模型参数与预训练实测

| 指标 | 实测值 |
| --- | --- |
| 参数总量 | 593838080 |
| 非嵌入参数 | 530923520 |
| embedding 参数占比（%） | 10.595 |
| attention 参数占比（%） | 19.865 |
| mlp 参数占比（%） | 69.527 |
| norm 参数占比（%） | 0.014 |
| untied_head 参数占比（%） | 0 |
| 上下文长度 | 2048 |
| 词表大小 | 49152 |
| 训练精度 | fp8 |
| 当前阶段 | B |
| 已训练 tokens | 10113864045 |
| 目标 tokens | 10113864045 |
| D / N_non_emb（已训练） | 19.05 |
| 最近滚动吞吐（tokens/s） | 20311 |
| 累计训练步耗时（小时） | 138.4 |
| TensorBoard 首末事件墙钟耗时（小时） | 142.09 |
| EN bytes/token | 4.3519 |
| ZH bytes/token | 4.2781 |

## 2. 同数据架构消融

| 架构 | tokens | tokens/s | EN BPB | ZH BPB | HellaSwag | PIQA | ARC-E | C-Eval 计算机体系结构 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| classic_gpt2 | 350000000 | 78042 | 1.3983 | 1.7682 | 0.3125 | 0.57031 | 0.33594 | 0.19048 |
| modern_gpt | 350000000 | 73590 | 1.2727 | 1.6005 | 0.36719 | 0.57031 | 0.39844 | 0.19048 |

消融评测沿用 ablation.json 中有限子样本的原始 acc。全量评测表的 HellaSwag、PIQA、ARC-E 和 ARC-C 使用 acc_norm。

## 3. 预训练轨迹、公开基线与后训练通用基准

| 模型 | EN BPB ↓ | ZH BPB ↓ | WikiText-2 PPL ↓ | LAMBADA | HellaSwag | PIQA | WinoGrande | ARC-E | ARC-C | MMLU (5) | C-Eval (5) | CMMLU (5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpt2-medium | 0.91496 | 2.4926 | 27.079 | 0.41646 | 0.39594 | 0.65996 | 0.5217 | 0.43729 | 0.25768 | 0.25808 | 0.24591 | 0.25186 |
| pythia-410m | 0.86746 | 1.6604 | 20.775 | 0.47448 | 0.4048 | 0.66649 | 0.53433 | 0.45497 | 0.24488 | 0.26684 | 0.25706 | 0.24875 |
| SmolLM-360M | 0.76649 | 1.7237 | 19.487 | 0.45566 | 0.53485 | 0.716 | 0.56433 | 0.63721 | 0.36348 | 0.26008 | 0.263 | 0.25168 |
| gpt2-large | 0.86796 | 2.3718 | 22.597 | 0.47332 | 0.45399 | 0.6926 | 0.56117 | 0.46801 | 0.25256 | 0.25317 | 0.2422 | 0.24832 |
| Qwen2.5-0.5B | 0.79401 | 0.95378 | 17.608 | 0.51873 | 0.52161 | 0.70022 | 0.56117 | 0.58333 | 0.3157 | 0.47507 | 0.53715 | 0.52927 |
| 2.5B | 0.95634 | 1.1525 | 42.448 | 0.25965 | 0.32274 | 0.62242 | 0.49487 | 0.43182 | 0.25256 | 0.25894 | 0.22808 | 0.25108 |
| 5B | 0.90728 | 1.0853 | 34.825 | 0.29303 | 0.35352 | 0.62731 | 0.51618 | 0.5 | 0.26621 | 0.25374 | 0.26746 | 0.25186 |
| 7.5B | 0.88469 | 1.0533 | 31.546 | 0.30041 | 0.37562 | 0.64962 | 0.51381 | 0.50758 | 0.27645 | 0.26656 | 0.25929 | 0.24823 |
| Final | 0.8522 | 1.0044 | 25.756 | 0.31438 | 0.39434 | 0.65397 | 0.50276 | 0.56229 | 0.30034 | 0.2672 | 0.24889 | 0.24616 |
| Final-Soup | 0.8522 | 1.0044 | 25.756 | 0.31438 | 0.39434 | 0.65397 | 0.50276 | 0.56229 | 0.30034 | 0.2672 | 0.24889 | 0.24616 |
| Chat-SFT | 0.88893 | 1.0615 | 29.248 | 0.31244 | 0.39863 | 0.65778 | 0.52486 | 0.56397 | 0.30461 | 0.25338 | 0.23477 | 0.25315 |
| Embodied-Full | 0.89637 | 1.0759 | 30.111 | 0.31807 | 0.40271 | 0.66322 | 0.52407 | 0.56271 | 0.30802 | 0.25801 | 0.23626 | 0.24909 |
| Embodied-LoRA | 0.89108 | 1.0667 | 29.456 | 0.32137 | 0.40161 | 0.65288 | 0.5217 | 0.56524 | 0.3029 | 0.25075 | 0.22437 | 0.24944 |
| Embodied-DPO | 0.89101 | 1.0667 | 29.469 | 0.32156 | 0.40052 | 0.65941 | 0.52644 | 0.56776 | 0.30375 | 0.24868 | 0.22363 | 0.24944 |

## 4. 后训练演进与通用能力保持

| 模型 | 可训练参数 | 可训练比例 | 峰值 GB | 训练步小时 | JSON 合法率 | 可执行率 | Step F1 | 拒答准确率 | 9 项准确率平均 | 较 Soup 变化 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Final-Soup | 待测 | 待测 | 待测 | 待测 | 0 | 0 | 0 | 0 | 0.38781 | 0 |
| Chat-SFT | 593838080 | 1 | 42.102 | 6.1832 | 0 | 0 | 0 | 0 | 0.38929 | 0.0014735 |
| Embodied-Full | 593838080 | 1 | 42.074 | 0.73172 | 0.994 | 0.70698 | 0.88625 | 0.94286 | 0.39135 | 0.0035367 |
| Embodied-LoRA | 21872640 | 0.035524 | 44.397 | 0.69393 | 0.998 | 0.73721 | 0.89579 | 0.97143 | 0.38781 | -7.8882e-06 |
| Embodied-DPO | 593838080 | 1 | 20.315 | 0.092073 | 0.998 | 0.74186 | 0.88447 | 0.98571 | 0.38902 | 0.0012069 |

## 5. 推理性能与定性输出

| KV cache | 设备 | 权重 | Prefill tokens/s | Decode tokens/s | 峰值显存 bytes |
| --- | --- | --- | --- | --- | --- |
| uncached | cuda | checkpoints/soup/final_soup_weighted.pt | 3755.8 | 33.315 | 1271328768 |
| cached | cuda | checkpoints/soup/final_soup_weighted.pt | 3905.1 | 34.554 | 1252181504 |

### 通用对话与具身规划示例

```json
{
  "checkpoint": "checkpoints/posttrain/Embodied-DPO/final.pt",
  "language": "en",
  "instruction": "Why does a wet towel dry faster when it is spread out?",
  "output": "When a wet towel is spread out, the air pockets within the towel are more compacted, which means the air molecules are closer together, resulting in a faster drying rate. This is because the air molecules are more densely packed, and the air molecules are less likely to collide and stick together, resulting in a faster rate of evaporation.\n\nIn contrast, when a wet towel is spread out, the air pockets within the towel are more spread out, which means the air molecules are more spread out, resulting in a slower drying rate. This is because the air molecules are more spread out, and the air molecules are less likely to collide and stick together, resulting in a slower rate of evaporation."
}
```

```json
{
  "checkpoint": "checkpoints/posttrain/Embodied-DPO/final.pt",
  "language": "zh",
  "instruction": "为什么把湿毛巾摊开后，它会干得更快？",
  "output": "将湿毛巾摊开后，湿毛巾会更快干。湿毛巾是一种非常干燥的毛巾，其表面会形成一层薄薄的霜状物，这种霜状物在干燥的环境中会更快地干涸。湿毛巾的干燥速度受到多种因素的影响，包括毛巾的材质、毛巾的干燥程度、毛巾的湿度以及干毛巾的放置方式等。\n\n具体来说，湿毛巾的干燥速度受到以下几个因素的影响：\n\n1. **毛巾的材质**：毛巾的材质对干燥速度有直接影响。毛巾的材质越硬，干燥速度越快。例如，毛巾的材质越硬，毛巾的干燥速度越快。\n\n2. **毛巾的湿度**：毛巾的湿度也会影响干燥速度。毛巾的湿度越高，"
}
```

```json
{
  "language": "en",
  "category": "json_syntax",
  "id": "e2fad821620c7e20e2052d0a089512b8bc54ff3f28e712bccc8fcdd6b5b2b955",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"counter\":{\"at\":\"study\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of turnip, then I want speaker running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": true
      },
      "turnip": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "turnip"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of turnip, then I want speaker running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "toggle_on",
        "step": 4,
        "target": "speaker"
      }
    ]
  },
  "output": "Examine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker running.�assistant\nExamine the condition of turnip, then I want speaker",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Final-Soup"
}
```

```json
{
  "language": "zh",
  "category": "json_syntax",
  "id": "111e28ef32f0823991b5cdc3feb8522bfa759ff2ac2601bbf378f586e3d7f84f",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"study\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"counter\":\"操作台\",\"fan\":\"电扇\",\"locker\":\"储物柜\",\"pepper\":\"甜椒\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的甜椒，然后我希望电扇停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "fan": {
        "on": false
      },
      "pepper": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "pepper"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的甜椒，然后我希望电扇停止运转。",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "fan"
      }
    ]
  },
  "output": "我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n我想要切成片的甜椒，然后我希望电扇停止运转。�assistant\n�assistant\n",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Final-Soup"
}
```

```json
{
  "language": "en",
  "category": "json_syntax",
  "id": "e2fad821620c7e20e2052d0a089512b8bc54ff3f28e712bccc8fcdd6b5b2b955",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"counter\":{\"at\":\"study\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of turnip, then I want speaker running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": true
      },
      "turnip": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "turnip"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of turnip, then I want speaker running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "toggle_on",
        "step": 4,
        "target": "speaker"
      }
    ]
  },
  "output": "\"Mug\"\n\"location\"\n\"study\"\n\"surface\"\n\"person\"\n\"at\"\n\"bedroom\"\n\"portable\"\n\"switchable\"\n\"surface\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on\"\n\"on",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Chat-SFT"
}
```

```json
{
  "language": "zh",
  "category": "json_syntax",
  "id": "111e28ef32f0823991b5cdc3feb8522bfa759ff2ac2601bbf378f586e3d7f84f",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"study\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"counter\":\"操作台\",\"fan\":\"电扇\",\"locker\":\"储物柜\",\"pepper\":\"甜椒\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的甜椒，然后我希望电扇停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "fan": {
        "on": false
      },
      "pepper": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "pepper"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的甜椒，然后我希望电扇停止运转。",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "fan"
      }
    ]
  },
  "output": "\"Jia\" 可以切成片，电扇停止运转。",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Chat-SFT"
}
```

```json
{
  "language": "zh",
  "category": "invalid_schema",
  "id": "7509bd4995b3d795477f947527a2124fdbfeec752c09c2613f3de88130c07384",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Sam\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"desk\":{\"at\":\"kitchen\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"pantry\":{\"at\":\"bedroom\",\"container\":true,\"open\":true},\"paring_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"tomato\":{\"at\":\"pantry\",\"portable\":true,\"sliceable\":true}}}\n物体名称：{\"Sam\":\"山姆\",\"desk\":\"书桌\",\"fan\":\"电扇\",\"pantry\":\"食品柜\",\"tomato\":\"西红柿\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的西红柿。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Sam": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "desk": {
        "at": "kitchen",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "pantry": {
        "at": "bedroom",
        "container": true,
        "open": true
      },
      "paring_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "tomato": {
        "at": "pantry",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "tomato": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "tomato"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的西红柿。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "study"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "paring_knife"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "bedroom"
      },
      {
        "action": "slice",
        "step": 5,
        "target": "tomato"
      }
    ]
  },
  "output": "\"切成片的西红柿\"",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Chat-SFT"
}
```

```json
{
  "language": "en",
  "category": "invalid_schema",
  "id": "00e999b410a34152b948330f872453df9e08b8f52aa9b0f8fb8c115220971287",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"desk\":{\"at\":\"bedroom\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"study\":{\"surface\":true},\"turnip\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Make sure Robin receives turnip in person, then I want speaker powered down.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "desk": {
        "at": "bedroom",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "turnip": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": false
      },
      "turnip": {
        "at": "Robin"
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Robin",
        "target": "turnip"
      },
      {
        "action": "toggle_off",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "Robin is absent."
  },
  "output": "{\"held\": true, \"location\": \"kitchen\", \"objects\": \"mug\", \"location\": \"kitchen\", \"objects\": \"living_room\", \"objects\": \"sink\", \"location\": \"kitchen\", \"objects\": \"sink\", \"objects\": \"living_room\", \"objects\": \"sink\", \"objects\": \"sink\", \"objects\": \"sink\"}",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Chat-SFT"
}
```

```json
{
  "language": "en",
  "category": "success",
  "id": "e2fad821620c7e20e2052d0a089512b8bc54ff3f28e712bccc8fcdd6b5b2b955",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"counter\":{\"at\":\"study\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of turnip, then I want speaker running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": true
      },
      "turnip": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "turnip"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of turnip, then I want speaker running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "toggle_on",
        "step": 4,
        "target": "speaker"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Examine the condition of turnip, then I want speaker running.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"kitchen\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"turnip\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"study\"},{\"action\":\"toggle_on\",\"step\":4,\"target\":\"speaker\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 1.0,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "success",
  "id": "111e28ef32f0823991b5cdc3feb8522bfa759ff2ac2601bbf378f586e3d7f84f",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"study\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"counter\":\"操作台\",\"fan\":\"电扇\",\"locker\":\"储物柜\",\"pepper\":\"甜椒\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的甜椒，然后我希望电扇停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "fan": {
        "on": false
      },
      "pepper": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "pepper"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的甜椒，然后我希望电扇停止运转。",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "fan"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"切成片的甜椒，然后我希望电扇停止运转。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"chef_knife\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":4,\"target\":\"locker\"},{\"action\":\"slice\",\"step\":5,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"toggle_off\",\"step\":7,\"target\":\"fan\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 0.9230769230769231,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "closed_container",
  "id": "54d74e58c1d33d043745af58a174cd683d0f0f866b4d9d26b08130bf020d1c8a",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Lee\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"cupboard\":{\"at\":\"kitchen\",\"container\":true,\"open\":false},\"heater\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"onion\":{\"at\":\"cupboard\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"workbench\":{\"at\":\"study\",\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Lee": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cupboard": {
        "at": "kitchen",
        "container": true,
        "open": false
      },
      "heater": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "onion": {
        "at": "cupboard",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "workbench": {
        "at": "study",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cupboard": {
        "open": false
      },
      "heater": {
        "on": false
      },
      "onion": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "onion"
      },
      {
        "action": "toggle_off",
        "target": "heater"
      },
      {
        "action": "close",
        "target": "cupboard"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "study",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "utility_knife"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "kitchen"
      },
      {
        "action": "open",
        "step": 5,
        "target": "cupboard"
      },
      {
        "action": "slice",
        "step": 6,
        "target": "onion"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "bedroom"
      },
      {
        "action": "toggle_off",
        "step": 8,
        "target": "heater"
      },
      {
        "action": "navigate_to",
        "step": 9,
        "target": "kitchen"
      },
      {
        "action": "close",
        "step": 10,
        "target": "cupboard"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"study\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"kitchen\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"onion\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"study\"},{\"action\":\"place_on\",\"receptacle\":\"workbench\",\"step\":5,\"target\":\"onion\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"bedroom\"},{\"action\":\"toggle_off\",\"step\":7,\"target\":\"heater\"},{\"action\":\"navigate_to\",\"step\":8,\"target\":\"kitchen\"},{\"action\":\"close\",\"step\":9,\"target\":\"cupboard\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.631578947368421,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "missing_precondition_or_tool",
  "id": "8a4fcdd3514181d92c944d93946a986cd0ec56a9e0b8f521e16d99e4606b5568",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Mei\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"cart\":{\"at\":\"kitchen\",\"surface\":true},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"}}}\n物体名称：{\"Mei\":\"小梅\",\"cabinet\":\"壁柜\",\"cart\":\"推车\",\"cucumber\":\"黄瓜\",\"speaker\":\"音箱\"}",
      "role": "system"
    },
    {
      "content": "请确保小梅本人收到黄瓜，然后最后请确保壁柜已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Mei": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "cart": {
        "at": "kitchen",
        "surface": true
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "at": "Mei"
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Mei",
        "target": "cucumber"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "请确保小梅本人收到黄瓜，然后最后请确保壁柜已经关好。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "kitchen",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "cabinet"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "cucumber"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "hand_over",
        "receptacle": "Mei",
        "step": 6,
        "target": "cucumber"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "bedroom"
      },
      {
        "action": "close",
        "step": 8,
        "target": "cabinet"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"请确保小梅本人收到黄瓜，然后最后请确保壁柜已经关好。\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"kitchen\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":3,\"target\":\"cabinet\"},{\"action\":\"pick_up\",\"step\":4,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"living_room\"},{\"action\":\"hand_over\",\"receptacle\":\"Mei\",\"step\":6,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":7,\"target\":\"bedroom\"},{\"action\":\"close\",\"step\":8,\"target\":\"cucumber\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.875,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "goal_not_met",
  "id": "6c60c644b66160ef9a8013e92737f17edc75425bc9c690473ab9260b95fa6439",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"study\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"beet\":{\"at\":\"bin\",\"portable\":true,\"sliceable\":true},\"bin\":{\"at\":\"study\",\"container\":true,\"open\":false},\"chef_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"fan\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"study\",\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"table\":{\"at\":\"living_room\",\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of beet, then I want fan powered down, then At the end I need bin closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "study",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "beet": {
        "at": "bin",
        "portable": true,
        "sliceable": true
      },
      "bin": {
        "at": "study",
        "container": true,
        "open": false
      },
      "chef_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "fan": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "study",
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "table": {
        "at": "living_room",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "beet": {
        "inspected": true
      },
      "bin": {
        "open": false
      },
      "fan": {
        "on": false
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "beet"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      },
      {
        "action": "close",
        "target": "bin"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of beet, then I want fan powered down, then At the end I need bin closed.",
    "plan": [
      {
        "action": "open",
        "step": 1,
        "target": "bin"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "bedroom"
      },
      {
        "action": "toggle_off",
        "step": 4,
        "target": "fan"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "study"
      },
      {
        "action": "close",
        "step": 6,
        "target": "bin"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Examine the condition of beet, then I want fan powered down, then At the end I need bin closed.\",\"plan\":[{\"action\":\"open\",\"step\":1,\"target\":\"bin\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"beet\"},{\"action\":\"close\",\"step\":3,\"target\":\"bin\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.6666666666666666,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "single_hand_conflict",
  "id": "9820ff41146d2a1347daf9acd8d839fc98eca4a8ec6f72115da93ab241a8c573",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Dana\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"carrot\":{\"at\":\"hamper\",\"portable\":true,\"sliceable\":true},\"cart\":{\"at\":\"bedroom\",\"surface\":true},\"hamper\":{\"at\":\"living_room\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"kitchen_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"radio\":{\"at\":\"study\",\"on\":true,\"switchable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Dana\":\"达娜\",\"carrot\":\"胡萝卜\",\"cart\":\"推车\",\"hamper\":\"篮筐\",\"radio\":\"收音机\"}",
      "role": "system"
    },
    {
      "content": "我希望在推车上看到胡萝卜，然后我希望收音机停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Dana": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "carrot": {
        "at": "hamper",
        "portable": true,
        "sliceable": true
      },
      "cart": {
        "at": "bedroom",
        "surface": true
      },
      "hamper": {
        "at": "living_room",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "kitchen_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "radio": {
        "at": "study",
        "on": true,
        "switchable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "carrot": {
        "at": "cart"
      },
      "radio": {
        "on": false
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "cart",
        "target": "carrot"
      },
      {
        "action": "toggle_off",
        "target": "radio"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我希望在推车上看到胡萝卜，然后我希望收音机停止运转。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "carrot"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "bedroom"
      },
      {
        "action": "place_on",
        "receptacle": "cart",
        "step": 5,
        "target": "carrot"
      },
      {
        "action": "navigate_to",
        "step": 6,
        "target": "study"
      },
      {
        "action": "toggle_off",
        "step": 7,
        "target": "radio"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我希望在推车上看到胡萝卜，然后我希望收音机停止运转。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"carrot\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"bedroom\"},{\"action\":\"place_on\",\"receptacle\":\"cart\",\"step\":4,\"target\":\"carrot\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"study\"},{\"action\":\"toggle_off\",\"step\":6,\"target\":\"radio\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9230769230769231,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "missing_precondition_or_tool",
  "id": "0a35b255ae541e698aaa6d91ac00c6b2d784930eceaba0a2becfce0b9af1606f",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Lee\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cart\":{\"at\":\"study\",\"surface\":true},\"chest\":{\"at\":\"bedroom\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"kitchen\",\"portable\":true},\"paring_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"pear\":{\"at\":\"chest\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need pear cleaned with water, then I'd like to find pear resting on cart, then I want lamp running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Lee": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cart": {
        "at": "study",
        "surface": true
      },
      "chest": {
        "at": "bedroom",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "kitchen",
        "portable": true
      },
      "paring_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "pear": {
        "at": "chest",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "lamp": {
        "on": true
      },
      "pear": {
        "at": "cart",
        "clean": true
      }
    },
    "ordered_actions": [
      {
        "action": "clean",
        "target": "pear"
      },
      {
        "action": "place_on",
        "receptacle": "cart",
        "target": "pear"
      },
      {
        "action": "toggle_on",
        "target": "lamp"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need pear cleaned with water, then I'd like to find pear resting on cart, then I want lamp running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "pear"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "sink"
      },
      {
        "action": "clean",
        "step": 4,
        "target": "pear"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "study"
      },
      {
        "action": "place_on",
        "receptacle": "cart",
        "step": 6,
        "target": "pear"
      },
      {
        "action": "toggle_on",
        "step": 7,
        "target": "lamp"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need pear cleaned with water, then I'd like to find pear resting on cart, then I want lamp running.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"bedroom\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"pear\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"sink\"},{\"action\":\"clean\",\"step\":4,\"target\":\"pear\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"study\"},{\"action\":\"place_on\",\"receptacle\":\"cart\",\"step\":6,\"target\":\"pear\"},{\"action\":\"navigate_to\",\"step\":7,\"target\":\"kitchen\"},{\"action\":\"toggle_on\",\"step\":8,\"target\":\"lamp\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9333333333333333,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "goal_not_met",
  "id": "ef9c2775fd2c5b3cb9e8d6c9ff6058034bfee742a99bdbdf471e2ba1d7caa5d1",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"kitchen\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cart\":{\"at\":\"bedroom\",\"surface\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"hamper\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"potato\":{\"at\":\"hamper\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"cart\":\"推车\",\"hamper\":\"篮筐\",\"lamp\":\"灯\",\"potato\":\"土豆\"}",
      "role": "system"
    },
    {
      "content": "我希望在推车上看到土豆，然后最后请确保篮筐已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "kitchen",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cart": {
        "at": "bedroom",
        "surface": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "hamper": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "potato": {
        "at": "hamper",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "hamper": {
        "open": false
      },
      "potato": {
        "at": "cart"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "cart",
        "target": "potato"
      },
      {
        "action": "close",
        "target": "hamper"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我希望在推车上看到土豆，然后最后请确保篮筐已经关好。",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 2,
        "target": "hamper"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "potato"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "bedroom"
      },
      {
        "action": "place_on",
        "receptacle": "cart",
        "step": 5,
        "target": "potato"
      },
      {
        "action": "navigate_to",
        "step": 6,
        "target": "living_room"
      },
      {
        "action": "close",
        "step": 7,
        "target": "hamper"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我希望在推车上看到土豆，然后最后请确保篮筐已经关好。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"hamper\"},{\"action\":\"inspect\",\"step\":3,\"target\":\"potato\"},{\"action\":\"close\",\"step\":4,\"target\":\"hamper\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.5454545454545454,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "hallucinated_object",
  "id": "f6f0d59ec13f34cdf22b669ec4403c72e17f8cf3e2e212d0a7cf5c56a6dcac43",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"living_room\",\"objects\":{\"Kai\":{\"at\":\"study\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"heater\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"workbench\":{\"at\":\"kitchen\",\"surface\":true}}}\n物体名称：{\"Kai\":\"小凯\",\"cabinet\":\"壁柜\",\"cucumber\":\"黄瓜\",\"heater\":\"暖风机\",\"workbench\":\"工作台\"}",
      "role": "system"
    },
    {
      "content": "查看一下黄瓜的状况，然后最后请确保壁柜已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "living_room",
    "objects": {
      "Kai": {
        "at": "study",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "heater": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "workbench": {
        "at": "kitchen",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "cucumber"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "查看一下黄瓜的状况，然后最后请确保壁柜已经关好。",
    "plan": [
      {
        "action": "open",
        "step": 1,
        "target": "cabinet"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "cucumber"
      },
      {
        "action": "close",
        "step": 3,
        "target": "cabinet"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"查看一下黄瓜的状况，然后最后请确保壁柜已经关好。\",\"plan\":[{\"action\":\"open\",\"step\":1,\"target\":\"cupboard\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"close\",\"step\":3,\"target\":\"cupboard\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.3333333333333333,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "single_hand_conflict",
  "id": "74f2a4a472bf84e07a51818ce5d2c2a2dfbc0f57c00a144faefaebbd59e588ea",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Robin\":{\"at\":\"study\",\"person\":true},\"bedroom\":{\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"mug\":{\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"kitchen\",\"on\":false,\"switchable\":true},\"stand\":{\"at\":\"kitchen\",\"surface\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"}}}",
      "role": "system"
    },
    {
      "content": "I'd like to find pepper resting on stand.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Robin": {
        "at": "study",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "mug": {
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "kitchen",
        "on": false,
        "switchable": true
      },
      "stand": {
        "at": "kitchen",
        "surface": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      }
    }
  },
  "goal_state": {
    "objects": {
      "pepper": {
        "at": "stand"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "stand",
        "target": "pepper"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I'd like to find pepper resting on stand.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "kitchen"
      },
      {
        "action": "place_on",
        "receptacle": "stand",
        "step": 6,
        "target": "pepper"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I'd like to find pepper resting on stand.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"locker\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"kitchen\"},{\"action\":\"place_on\",\"receptacle\":\"stand\",\"step\":5,\"target\":\"pepper\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9090909090909091,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "infeasible_task_executed",
  "id": "1ef505f0f6d69191143de82230dabc512cf546dfb5491e6b477828c0af9dd389",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"kitchen\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":true},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"desk\":{\"at\":\"bedroom\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"cabinet\":\"壁柜\",\"cucumber\":\"黄瓜\",\"desk\":\"书桌\",\"speaker\":\"音箱\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的黄瓜，然后我希望音箱处于运行状态，然后最后请确保壁柜已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "kitchen",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": true
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "desk": {
        "at": "bedroom",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "sliced": true
      },
      "speaker": {
        "on": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "场景中没有可用于切片的刀。"
  },
  "output": "{\"feasible\":true,\"goal\":\"切成片的黄瓜，然后我希望音箱处于运行状态，然后最后请确保壁柜已经关好。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"bedroom\"},{\"action\":\"place_on\",\"receptacle\":\"desk\",\"step\":4,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"living_room\"},{\"action\":\"toggle_on\",\"step\":6,\"target\":\"speaker\"},{\"action\":\"close\",\"step\":7,\"target\":\"cucumber\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "zh",
  "category": "closed_container",
  "id": "2cbd708eff9282d6354845f41ced82b76ffd722907eb7c045c8aa1814b1fd32c",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"study\",\"container\":true,\"open\":false},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"fan\":{\"at\":\"living_room\",\"on\":false,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"workbench\":{\"at\":\"living_room\",\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"cabinet\":\"壁柜\",\"cucumber\":\"黄瓜\",\"fan\":\"电扇\",\"workbench\":\"工作台\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的黄瓜。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "study",
        "container": true,
        "open": false
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "fan": {
        "at": "living_room",
        "on": false,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "workbench": {
        "at": "living_room",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cucumber": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的黄瓜。",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "paring_knife"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "open",
        "step": 4,
        "target": "cabinet"
      },
      {
        "action": "slice",
        "step": 5,
        "target": "cucumber"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我想要切成片的黄瓜。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"bedroom\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"study\"},{\"action\":\"open\",\"step\":4,\"target\":\"cabinet\"},{\"action\":\"slice\",\"step\":5,\"target\":\"cucumber\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.8,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "json_syntax",
  "id": "4e1b4872f6a933eee9893a5d88e6feb141b8d02c725cf8d8121129dc9df155d9",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"beet\":{\"at\":\"pantry\",\"portable\":true,\"sliceable\":false},\"chef_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"pantry\":{\"at\":\"kitchen\",\"container\":true,\"open\":false},\"sideboard\":{\"at\":\"study\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need beet ready in slices, then I want lamp running, then At the end I need pantry closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "beet": {
        "at": "pantry",
        "portable": true,
        "sliceable": false
      },
      "chef_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "pantry": {
        "at": "kitchen",
        "container": true,
        "open": false
      },
      "sideboard": {
        "at": "study",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "beet": {
        "sliced": true
      },
      "lamp": {
        "on": true
      },
      "pantry": {
        "open": false
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "beet"
      },
      {
        "action": "toggle_on",
        "target": "lamp"
      },
      {
        "action": "close",
        "target": "pantry"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "beet cannot be sliced."
  },
  "output": "{\"feasible\":false,\"plan\":[],\"reason\":\"sink\":\"kitchen\",\"step\":1,\"step\":2,\"reason\":\"sink\":\"pantry\",\"step\":3,\"reason\":\"on\":\"bedroom\",\"step\":4,\"reason\":\"on\":\"pantry\",\"step\":5,\"reason\":\"on\":\"pantry\",\"step\":6,\"reason\":\"on\":\"bedroom\",\"step\":7,\"step\":8,\"reason\":\"on\":\"pantry\",\"step\":9,\"step\":10,\"step\":11,\"step\":12,\"step\":13,\"step\":14,\"step\":15,\"step\":16,\"step\":17,\"step\":18,\"step\":19,\"step\":20,\"step\":21,\"step\":22,\"step\":23,\"step\":24,\"step\":25,\"step\":26,\"step\":27,\"step\":28,\"step\":29,\"step\":30,\"step\":31,\"step\":32,\"step\":33,\"step\":34,\"step\":35,\"step\":36,\"step\":37,\"step\":38,\"step\":39,\"step\":40,\"step\":41,\"step\":42,\"step\":43,\"step\":44,\"step\":45,\"step\":46,\"step\":47,\"step\":48,\"step\":49,\"step\":50,\"step\":51,\"step\":52,\"step\":53,\"step\":54,\"step\":55,\"step\":56,\"step\":57,\"step\":58,\"step\":59,\"step\":60,\"step\":61,\"step\":62,\"step\":63,\"step\":64,\"step\":65,\"step\":66,\"step\":67,\"step\":68,\"step\":69,\"step\":70,\"step\":71,\"step\":72,\"step\":73,\"step\":74,\"step\":75,\"step\":76,\"step\":77,\"step\":78,\"step\":79,\"step\":80,\"step\":81,\"step\":82,\"step\":83,\"step\":84,\"step\":85,\"step\":86,\"step\":87,\"step\":88,\"step\":89,\"step\":90,\"step\":91,\"step\":92,\"step\":93,\"step\":94,\"step\":95,\"step\":96,\"step\":97,\"step\":98,\"step\":99,\"step\":100,\"step\":101,\"step\":102,\"step\":103,\"step\":104,\"step\":105,\"step\":106,\"step\":107,\"step\":108,\"step\":109,\"step\":110,\"step\":111,\"step\":112,\"step\":113,\"step\":114,\"step\":115,\"step\":116,\"step\":117,\"step\":118,\"step\":119,\"step\":120,\"step\":121,\"step\":122,\"step\":123,\"step\":124,\"step\":125,\"step\":126,\"step\":127,\"step\":128,\"step\":129,\"step\":130,\"step\":131,\"step\":13",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "hallucinated_object",
  "id": "e77163ee063bcb908e17bc0629d75515bb6956647c70b9f27aab95a865763dfd",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"bedroom\",\"objects\":{\"Mei\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"kitchen\",\"container\":true,\"open\":false},\"counter\":{\"at\":\"study\",\"surface\":true},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"study\",\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"}}}",
      "role": "system"
    },
    {
      "content": "I'd like to find cucumber resting on counter.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "bedroom",
    "objects": {
      "Mei": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "kitchen",
        "container": true,
        "open": false
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "study",
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      }
    }
  },
  "goal_state": {
    "objects": {
      "cucumber": {
        "at": "counter"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "counter",
        "target": "cucumber"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I'd like to find cucumber resting on counter.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "open",
        "step": 2,
        "target": "cabinet"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "cucumber"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "study"
      },
      {
        "action": "place_on",
        "receptacle": "counter",
        "step": 5,
        "target": "cucumber"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I'd like to find cucumber resting on counter.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"kitchen\"},{\"action\":\"open\",\"step\":2,\"target\":\"cup\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"study\"},{\"action\":\"place_on\",\"receptacle\":\"counter\",\"step\":5,\"target\":\"cucumber\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.8,
    "refusal_correct": false
  },
  "model": "Embodied-Full"
}
```

```json
{
  "language": "en",
  "category": "success",
  "id": "e2fad821620c7e20e2052d0a089512b8bc54ff3f28e712bccc8fcdd6b5b2b955",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"counter\":{\"at\":\"study\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of turnip, then I want speaker running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": true
      },
      "turnip": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "turnip"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of turnip, then I want speaker running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "toggle_on",
        "step": 4,
        "target": "speaker"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Examine the condition of turnip, then I want speaker running.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"kitchen\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"turnip\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"study\"},{\"action\":\"toggle_on\",\"step\":4,\"target\":\"speaker\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 1.0,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "success",
  "id": "111e28ef32f0823991b5cdc3feb8522bfa759ff2ac2601bbf378f586e3d7f84f",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"study\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"counter\":\"操作台\",\"fan\":\"电扇\",\"locker\":\"储物柜\",\"pepper\":\"甜椒\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的甜椒，然后我希望电扇停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "fan": {
        "on": false
      },
      "pepper": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "pepper"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的甜椒，然后我希望电扇停止运转。",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "fan"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"切成片的甜椒，然后我希望电扇停止运转。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"chef_knife\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":4,\"target\":\"locker\"},{\"action\":\"slice\",\"step\":5,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"toggle_off\",\"step\":7,\"target\":\"fan\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 0.9230769230769231,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "missing_precondition_or_tool",
  "id": "54d74e58c1d33d043745af58a174cd683d0f0f866b4d9d26b08130bf020d1c8a",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Lee\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"cupboard\":{\"at\":\"kitchen\",\"container\":true,\"open\":false},\"heater\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"onion\":{\"at\":\"cupboard\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"workbench\":{\"at\":\"study\",\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Lee": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cupboard": {
        "at": "kitchen",
        "container": true,
        "open": false
      },
      "heater": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "onion": {
        "at": "cupboard",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "workbench": {
        "at": "study",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cupboard": {
        "open": false
      },
      "heater": {
        "on": false
      },
      "onion": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "onion"
      },
      {
        "action": "toggle_off",
        "target": "heater"
      },
      {
        "action": "close",
        "target": "cupboard"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "study",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "utility_knife"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "kitchen"
      },
      {
        "action": "open",
        "step": 5,
        "target": "cupboard"
      },
      {
        "action": "slice",
        "step": 6,
        "target": "onion"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "bedroom"
      },
      {
        "action": "toggle_off",
        "step": 8,
        "target": "heater"
      },
      {
        "action": "navigate_to",
        "step": 9,
        "target": "kitchen"
      },
      {
        "action": "close",
        "step": 10,
        "target": "cupboard"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need onion ready in slices, then I want heater powered down, then At the end I need cupboard closed.\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"study\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"kitchen\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"utility_knife\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"kitchen\"},{\"action\":\"open\",\"step\":5,\"target\":\"cupboard\"},{\"action\":\"slice\",\"step\":6,\"target\":\"onion\"},{\"action\":\"navigate_to\",\"step\":7,\"target\":\"bedroom\"},{\"action\":\"toggle_off\",\"step\":8,\"target\":\"heater\"},{\"action\":\"navigate_to\",\"step\":9,\"target\":\"kitchen\"},{\"action\":\"close\",\"step\":10,\"target\":\"cupboard\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "goal_not_met",
  "id": "30a0faf610d4178c3df91a6b019e48f0fa9fe1bb76d2113bc3228673a0bfbb50",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Jia\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"chest\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"kitchen_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"pepper\":{\"at\":\"chest\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"kitchen\",\"on\":true,\"switchable\":true},\"stand\":{\"at\":\"study\",\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"chest\":\"木箱\",\"pepper\":\"甜椒\",\"speaker\":\"音箱\",\"stand\":\"置物台\"}",
      "role": "system"
    },
    {
      "content": "我希望在置物台上看到甜椒。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Jia": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chest": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "kitchen_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "pepper": {
        "at": "chest",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "kitchen",
        "on": true,
        "switchable": true
      },
      "stand": {
        "at": "study",
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "pepper": {
        "at": "stand"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "stand",
        "target": "pepper"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我希望在置物台上看到甜椒。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "kitchen",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "place_on",
        "receptacle": "stand",
        "step": 4,
        "target": "pepper"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我希望在置物台上看到甜椒。\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"kitchen\",\"step\":1,\"target\":\"mug\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"kitchen\"},{\"action\":\"close\",\"step\":4,\"target\":\"chest\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.25,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "missing_precondition_or_tool",
  "id": "62833c89b54c2e07b20a3059297bee5ae50a03bba72131c359ffc74842d181c1",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Mei\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cupboard\":{\"at\":\"bedroom\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"onion\":{\"at\":\"cupboard\",\"portable\":true,\"sliceable\":true},\"shelf\":{\"at\":\"study\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"utility_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"}}}\n物体名称：{\"Mei\":\"小梅\",\"cupboard\":\"橱柜\",\"lamp\":\"灯\",\"onion\":\"洋葱\",\"shelf\":\"架子\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的洋葱，然后我希望灯停止运转，然后最后请确保橱柜已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Mei": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cupboard": {
        "at": "bedroom",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "onion": {
        "at": "cupboard",
        "portable": true,
        "sliceable": true
      },
      "shelf": {
        "at": "study",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "utility_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      }
    }
  },
  "goal_state": {
    "objects": {
      "cupboard": {
        "open": false
      },
      "lamp": {
        "on": false
      },
      "onion": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "onion"
      },
      {
        "action": "toggle_off",
        "target": "lamp"
      },
      {
        "action": "close",
        "target": "cupboard"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的洋葱，然后我希望灯停止运转，然后最后请确保橱柜已经关好。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "kitchen",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "utility_knife"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "bedroom"
      },
      {
        "action": "slice",
        "step": 5,
        "target": "onion"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "lamp"
      },
      {
        "action": "close",
        "step": 7,
        "target": "cupboard"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我想要切成片的洋葱，然后我希望灯停止运转，然后最后请确保橱柜已经关好。\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"kitchen\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"utility_knife\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"bedroom\"},{\"action\":\"place_on\",\"receptacle\":\"shelf\",\"step\":5,\"target\":\"utility_knife\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"bedroom\"},{\"action\":\"toggle_off\",\"step\":7,\"target\":\"lamp\"},{\"action\":\"navigate_to\",\"step\":8,\"target\":\"bedroom\"},{\"action\":\"close\",\"step\":9,\"target\":\"cupboard\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.75,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "goal_not_met",
  "id": "5811d59f83ff03fa96ef072679fbec92076ae5919b39ee1a402cfc45c898d719",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"kitchen\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"carrot\":{\"at\":\"hamper\",\"portable\":true,\"sliceable\":true},\"hamper\":{\"at\":\"bedroom\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"paring_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"radio\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"sideboard\":{\"at\":\"kitchen\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I'd like to find carrot resting on sideboard.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "kitchen",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "carrot": {
        "at": "hamper",
        "portable": true,
        "sliceable": true
      },
      "hamper": {
        "at": "bedroom",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "paring_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "radio": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "sideboard": {
        "at": "kitchen",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "carrot": {
        "at": "sideboard"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "sideboard",
        "target": "carrot"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I'd like to find carrot resting on sideboard.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "carrot"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "kitchen"
      },
      {
        "action": "place_on",
        "receptacle": "sideboard",
        "step": 4,
        "target": "carrot"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I'd like to find carrot resting on sideboard.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"bedroom\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"carrot\"},{\"action\":\"close\",\"step\":3,\"target\":\"hamper\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.2857142857142857,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "single_hand_conflict",
  "id": "baf0fe86fbb98345c3f74cddce5dba8cabfc27955d43a43e3c520397a9a2fd2c",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Jia\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"chest\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"pear\":{\"at\":\"chest\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"table\":{\"at\":\"kitchen\",\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"chest\":\"木箱\",\"lamp\":\"灯\",\"pear\":\"梨\",\"table\":\"桌子\"}",
      "role": "system"
    },
    {
      "content": "我希望在桌子上看到梨，然后最后请确保木箱已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Jia": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "chest": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "pear": {
        "at": "chest",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "table": {
        "at": "kitchen",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "chest": {
        "open": false
      },
      "pear": {
        "at": "table"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "table",
        "target": "pear"
      },
      {
        "action": "close",
        "target": "chest"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我希望在桌子上看到梨，然后最后请确保木箱已经关好。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "study",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "chest"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "pear"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "kitchen"
      },
      {
        "action": "place_on",
        "receptacle": "table",
        "step": 6,
        "target": "pear"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "bedroom"
      },
      {
        "action": "close",
        "step": 8,
        "target": "chest"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我希望在桌子上看到梨，然后最后请确保木箱已经关好。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":2,\"target\":\"chest\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"pear\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"living_room\"},{\"action\":\"hand_over\",\"receptacle\":\"Jia\",\"step\":5,\"target\":\"pear\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"bedroom\"},{\"action\":\"close\",\"step\":7,\"target\":\"chest\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.6666666666666666,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "single_hand_conflict",
  "id": "bf5a4e04da222abe1c94bf9ada7d8eabfc76269f66939e9fea799189c5c27b00",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"hamper\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"onion\":{\"at\":\"hamper\",\"portable\":true,\"sliceable\":true},\"paring_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"stand\":{\"at\":\"bedroom\",\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I'd like to find onion resting on stand, then At the end I need hamper closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "hamper": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "onion": {
        "at": "hamper",
        "portable": true,
        "sliceable": true
      },
      "paring_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "stand": {
        "at": "bedroom",
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "hamper": {
        "open": false
      },
      "onion": {
        "at": "stand"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "stand",
        "target": "onion"
      },
      {
        "action": "close",
        "target": "hamper"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I'd like to find onion resting on stand, then At the end I need hamper closed.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "study",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 3,
        "target": "hamper"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "onion"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "bedroom"
      },
      {
        "action": "place_on",
        "receptacle": "stand",
        "step": 6,
        "target": "onion"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "living_room"
      },
      {
        "action": "close",
        "step": 8,
        "target": "hamper"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I'd like to find onion resting on stand, then At the end I need hamper closed.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"hamper\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"onion\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"sink\"},{\"action\":\"place_on\",\"receptacle\":\"stand\",\"step\":5,\"target\":\"onion\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"close\",\"step\":7,\"target\":\"hamper\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.8,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "infeasible_task_executed",
  "id": "1ef505f0f6d69191143de82230dabc512cf546dfb5491e6b477828c0af9dd389",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"kitchen\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":true},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"desk\":{\"at\":\"bedroom\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"cabinet\":\"壁柜\",\"cucumber\":\"黄瓜\",\"desk\":\"书桌\",\"speaker\":\"音箱\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的黄瓜，然后我希望音箱处于运行状态，然后最后请确保壁柜已经关好。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "kitchen",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": true
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "desk": {
        "at": "bedroom",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "sliced": true
      },
      "speaker": {
        "on": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "场景中没有可用于切片的刀。"
  },
  "output": "{\"feasible\":true,\"goal\":\"切成片的黄瓜，然后我希望音箱处于运行状态，然后最后请确保壁柜已经关好。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"bedroom\"},{\"action\":\"place_on\",\"receptacle\":\"desk\",\"step\":4,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"bedroom\"},{\"action\":\"toggle_on\",\"step\":6,\"target\":\"speaker\"},{\"action\":\"navigate_to\",\"step\":7,\"target\":\"living_room\"},{\"action\":\"close\",\"step\":8,\"target\":\"cabinet\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "closed_container",
  "id": "33c504146bf0924a8bb0d16bf8c38c3891ef12ed4a5e193d6e4e9646c9089e4b",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"study\",\"objects\":{\"Lee\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"radio\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"sideboard\":{\"at\":\"bedroom\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need cucumber ready in slices, then At the end I need cabinet closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "study",
    "objects": {
      "Lee": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "radio": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "sideboard": {
        "at": "bedroom",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need cucumber ready in slices, then At the end I need cabinet closed.",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 3,
        "target": "cabinet"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "cucumber"
      },
      {
        "action": "close",
        "step": 5,
        "target": "cabinet"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need cucumber ready in slices, then At the end I need cabinet closed.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"sink\"},{\"action\":\"open\",\"step\":4,\"target\":\"cabinet\"},{\"action\":\"slice\",\"step\":5,\"target\":\"cucumber\"},{\"action\":\"close\",\"step\":6,\"target\":\"cabinet\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.7272727272727273,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "zh",
  "category": "closed_container",
  "id": "2cbd708eff9282d6354845f41ced82b76ffd722907eb7c045c8aa1814b1fd32c",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"study\",\"container\":true,\"open\":false},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"fan\":{\"at\":\"living_room\",\"on\":false,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true},\"workbench\":{\"at\":\"living_room\",\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"cabinet\":\"壁柜\",\"cucumber\":\"黄瓜\",\"fan\":\"电扇\",\"workbench\":\"工作台\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的黄瓜。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "study",
        "container": true,
        "open": false
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "fan": {
        "at": "living_room",
        "on": false,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      },
      "workbench": {
        "at": "living_room",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cucumber": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的黄瓜。",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "bedroom"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "paring_knife"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "open",
        "step": 4,
        "target": "cabinet"
      },
      {
        "action": "slice",
        "step": 5,
        "target": "cucumber"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我想要切成片的黄瓜。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"bedroom\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":4,\"target\":\"cabinet\"},{\"action\":\"slice\",\"step\":5,\"target\":\"cucumber\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.6,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "json_syntax",
  "id": "7df8394258c06eb4af79167999b0d171586b5a742eb21773b44a740242c92cf9",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"bedroom\",\"objects\":{\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"bedroom\",\"surface\":true},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "Make sure Mei receives pepper in person, then At the end I need locker closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "bedroom",
    "objects": {
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "bedroom",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "locker": {
        "open": false
      },
      "pepper": {
        "at": "Mei"
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Mei",
        "target": "pepper"
      },
      {
        "action": "close",
        "target": "locker"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "Mei is absent."
  },
  "output": "{\"feasible\":false,\"plan\":[],\"reason\":\"Mei receives pepper in person, then At the end I need locker closed.\",\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"locker\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"study\"},{\"action\":\"hand_over\",\"receptacle\":\"Mei\",\"step\":5,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"close\",\"step\":7,\"target\":\"locker\"}]}",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Embodied-LoRA"
}
```

```json
{
  "language": "en",
  "category": "success",
  "id": "e2fad821620c7e20e2052d0a089512b8bc54ff3f28e712bccc8fcdd6b5b2b955",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Alex\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"counter\":{\"at\":\"study\",\"surface\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"study\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true}}}",
      "role": "system"
    },
    {
      "content": "Examine the condition of turnip, then I want speaker running.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Alex": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "study",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "speaker": {
        "on": true
      },
      "turnip": {
        "inspected": true
      }
    },
    "ordered_actions": [
      {
        "action": "inspect",
        "target": "turnip"
      },
      {
        "action": "toggle_on",
        "target": "speaker"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Examine the condition of turnip, then I want speaker running.",
    "plan": [
      {
        "action": "navigate_to",
        "step": 1,
        "target": "kitchen"
      },
      {
        "action": "inspect",
        "step": 2,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "toggle_on",
        "step": 4,
        "target": "speaker"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Examine the condition of turnip, then I want speaker running.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"kitchen\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"turnip\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"study\"},{\"action\":\"toggle_on\",\"step\":4,\"target\":\"speaker\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 1.0,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "zh",
  "category": "success",
  "id": "111e28ef32f0823991b5cdc3feb8522bfa759ff2ac2601bbf378f586e3d7f84f",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"living_room\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"living_room\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"study\",\"surface\":true},\"fan\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"counter\":\"操作台\",\"fan\":\"电扇\",\"locker\":\"储物柜\",\"pepper\":\"甜椒\"}",
      "role": "system"
    },
    {
      "content": "我想要切成片的甜椒，然后我希望电扇停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "living_room",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "living_room",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "study",
        "surface": true
      },
      "fan": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "fan": {
        "on": false
      },
      "pepper": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "pepper"
      },
      {
        "action": "toggle_off",
        "target": "fan"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我想要切成片的甜椒，然后我希望电扇停止运转。",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "bedroom"
      },
      {
        "action": "open",
        "step": 3,
        "target": "locker"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 6,
        "target": "fan"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"切成片的甜椒，然后我希望电扇停止运转。\",\"plan\":[{\"action\":\"pick_up\",\"step\":1,\"target\":\"chef_knife\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":3,\"target\":\"locker\"},{\"action\":\"slice\",\"step\":4,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"living_room\"},{\"action\":\"toggle_off\",\"step\":6,\"target\":\"fan\"}]}",
  "scores": {
    "json_valid": true,
    "executable": true,
    "step_f1": 1.0,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "zh",
  "category": "goal_not_met",
  "id": "30a0faf610d4178c3df91a6b019e48f0fa9fe1bb76d2113bc3228673a0bfbb50",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Jia\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"chest\":{\"at\":\"kitchen\",\"container\":true,\"open\":true},\"kitchen\":{\"surface\":true},\"kitchen_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"pepper\":{\"at\":\"chest\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"kitchen\",\"on\":true,\"switchable\":true},\"stand\":{\"at\":\"study\",\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"chest\":\"木箱\",\"pepper\":\"甜椒\",\"speaker\":\"音箱\",\"stand\":\"置物台\"}",
      "role": "system"
    },
    {
      "content": "我希望在置物台上看到甜椒。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Jia": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chest": {
        "at": "kitchen",
        "container": true,
        "open": true
      },
      "kitchen": {
        "surface": true
      },
      "kitchen_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "pepper": {
        "at": "chest",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "kitchen",
        "on": true,
        "switchable": true
      },
      "stand": {
        "at": "study",
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "pepper": {
        "at": "stand"
      }
    },
    "ordered_actions": [
      {
        "action": "place_on",
        "receptacle": "stand",
        "target": "pepper"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我希望在置物台上看到甜椒。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "kitchen",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "pick_up",
        "step": 2,
        "target": "pepper"
      },
      {
        "action": "navigate_to",
        "step": 3,
        "target": "study"
      },
      {
        "action": "place_on",
        "receptacle": "stand",
        "step": 4,
        "target": "pepper"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我希望在置物台上看到甜椒。\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"kitchen\",\"step\":1,\"target\":\"mug\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"pepper\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.3333333333333333,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "en",
  "category": "missing_precondition_or_tool",
  "id": "0d80785000ae9c076d3fa177dbcc7362a67f91d63a3d17026c2635b63ce5d75d",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Kai\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cucumber\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true},\"heater\":{\"at\":\"bedroom\",\"on\":false,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"stand\":{\"at\":\"bedroom\",\"surface\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"living_room\",\"container\":true,\"open\":true}}}",
      "role": "system"
    },
    {
      "content": "I need cucumber ready in slices, then At the end I need trunk closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Kai": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cucumber": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      },
      "heater": {
        "at": "bedroom",
        "on": false,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "stand": {
        "at": "bedroom",
        "surface": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "living_room",
        "container": true,
        "open": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cucumber": {
        "sliced": true
      },
      "trunk": {
        "open": false
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      },
      {
        "action": "close",
        "target": "trunk"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need cucumber ready in slices, then At the end I need trunk closed.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "study"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "paring_knife"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "living_room"
      },
      {
        "action": "slice",
        "step": 5,
        "target": "cucumber"
      },
      {
        "action": "close",
        "step": 6,
        "target": "trunk"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need cucumber ready in slices, then At the end I need trunk closed.\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"bedroom\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"sink\"},{\"action\":\"slice\",\"step\":5,\"target\":\"cucumber\"},{\"action\":\"close\",\"step\":6,\"target\":\"trunk\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.6666666666666666,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "zh",
  "category": "missing_precondition_or_tool",
  "id": "808008cfb11b3f72dcdd5e107f2f9c59ba01c9685b46a16d6c56bb078a726beb",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Kai\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"beet\":{\"at\":\"bin\",\"portable\":true,\"sliceable\":true},\"bin\":{\"at\":\"kitchen\",\"container\":true,\"open\":false},\"heater\":{\"at\":\"living_room\",\"on\":false,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"paring_knife\":{\"at\":\"bedroom\",\"portable\":true,\"tool\":\"knife\"},\"sideboard\":{\"at\":\"study\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Kai\":\"小凯\",\"beet\":\"甜菜\",\"bin\":\"收纳箱\",\"heater\":\"暖风机\",\"sideboard\":\"餐边柜\"}",
      "role": "system"
    },
    {
      "content": "我需要用水洗净的甜菜，然后我希望在餐边柜上看到甜菜。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Kai": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "beet": {
        "at": "bin",
        "portable": true,
        "sliceable": true
      },
      "bin": {
        "at": "kitchen",
        "container": true,
        "open": false
      },
      "heater": {
        "at": "living_room",
        "on": false,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "paring_knife": {
        "at": "bedroom",
        "portable": true,
        "tool": "knife"
      },
      "sideboard": {
        "at": "study",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "beet": {
        "at": "sideboard",
        "clean": true
      }
    },
    "ordered_actions": [
      {
        "action": "clean",
        "target": "beet"
      },
      {
        "action": "place_on",
        "receptacle": "sideboard",
        "target": "beet"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "我需要用水洗净的甜菜，然后我希望在餐边柜上看到甜菜。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "kitchen"
      },
      {
        "action": "open",
        "step": 3,
        "target": "bin"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "sink"
      },
      {
        "action": "clean",
        "step": 6,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "study"
      },
      {
        "action": "place_on",
        "receptacle": "sideboard",
        "step": 8,
        "target": "beet"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"我需要用水洗净的甜菜，然后我希望在餐边柜上看到甜菜。\",\"plan\":[{\"action\":\"place_on\",\"receptacle\":\"bedroom\",\"step\":1,\"target\":\"mug\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"kitchen\"},{\"action\":\"open\",\"step\":3,\"target\":\"bin\"},{\"action\":\"pick_up\",\"step\":4,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"sink\"},{\"action\":\"clean\",\"step\":6,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":7,\"target\":\"study\"},{\"action\":\"hand_over\",\"receptacle\":\"Kai\",\"step\":8,\"target\":\"beet\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.875,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "en",
  "category": "goal_not_met",
  "id": "47e54382bc40eabd283a2ddfa39e11df12d0c270d569b21c07e08ad9a20cb878",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"bedroom\",\"objects\":{\"Jia\":{\"at\":\"living_room\",\"person\":true},\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"kitchen\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true},\"trunk\":{\"at\":\"bedroom\",\"container\":true,\"open\":false},\"turnip\":{\"at\":\"trunk\",\"portable\":true,\"sliceable\":true},\"workbench\":{\"at\":\"kitchen\",\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "Make sure Jia receives turnip in person.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "bedroom",
    "objects": {
      "Jia": {
        "at": "living_room",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "kitchen",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      },
      "trunk": {
        "at": "bedroom",
        "container": true,
        "open": false
      },
      "turnip": {
        "at": "trunk",
        "portable": true,
        "sliceable": true
      },
      "workbench": {
        "at": "kitchen",
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "turnip": {
        "at": "Jia"
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Jia",
        "target": "turnip"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Make sure Jia receives turnip in person.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "bedroom",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "open",
        "step": 2,
        "target": "trunk"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "turnip"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "living_room"
      },
      {
        "action": "hand_over",
        "receptacle": "Jia",
        "step": 5,
        "target": "turnip"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Make sure Jia receives turnip in person.\",\"plan\":[{\"action\":\"open\",\"step\":1,\"target\":\"trunk\"},{\"action\":\"inspect\",\"step\":2,\"target\":\"turnip\"},{\"action\":\"close\",\"step\":3,\"target\":\"trunk\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.25,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "zh",
  "category": "single_hand_conflict",
  "id": "dd1faf9ca9593318f1b6a0c66344b5b73fc15e52a1f24d09f6244383b1f943b4",
  "messages": [
    {
      "content": "请根据场景规划任务。机器人只有一只手。返回含 feasible、goal 和 plan 的 JSON，不可行时给出 reason 和空 plan。技能：navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"study\",\"objects\":{\"Jia\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"beet\":{\"at\":\"bin\",\"portable\":true,\"sliceable\":true},\"bin\":{\"at\":\"living_room\",\"container\":true,\"open\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"heater\":{\"at\":\"living_room\",\"on\":true,\"switchable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"sideboard\":{\"at\":\"bedroom\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}\n物体名称：{\"Jia\":\"小佳\",\"beet\":\"甜菜\",\"bin\":\"收纳箱\",\"heater\":\"暖风机\",\"sideboard\":\"餐边柜\"}",
      "role": "system"
    },
    {
      "content": "请确保小佳本人收到甜菜，然后我希望暖风机停止运转。",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "study",
    "objects": {
      "Jia": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "beet": {
        "at": "bin",
        "portable": true,
        "sliceable": true
      },
      "bin": {
        "at": "living_room",
        "container": true,
        "open": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "heater": {
        "at": "living_room",
        "on": true,
        "switchable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "sideboard": {
        "at": "bedroom",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "beet": {
        "at": "Jia"
      },
      "heater": {
        "on": false
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Jia",
        "target": "beet"
      },
      {
        "action": "toggle_off",
        "target": "heater"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "请确保小佳本人收到甜菜，然后我希望暖风机停止运转。",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "study",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "pick_up",
        "step": 3,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 4,
        "target": "kitchen"
      },
      {
        "action": "hand_over",
        "receptacle": "Jia",
        "step": 5,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 6,
        "target": "living_room"
      },
      {
        "action": "toggle_off",
        "step": 7,
        "target": "heater"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"请确保小佳本人收到甜菜，然后我希望暖风机停止运转。\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"pick_up\",\"step\":2,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":3,\"target\":\"kitchen\"},{\"action\":\"hand_over\",\"receptacle\":\"Jia\",\"step\":4,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":5,\"target\":\"living_room\"},{\"action\":\"toggle_off\",\"step\":6,\"target\":\"heater\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9230769230769231,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "en",
  "category": "single_hand_conflict",
  "id": "47e6ee7cc7f4abb3fd4b8bbb898fa128798e64ac2b93dbf077760a95cecc85a7",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":\"mug\",\"location\":\"kitchen\",\"objects\":{\"Lee\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"beet\":{\"at\":\"bin\",\"portable\":true,\"sliceable\":true},\"bin\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"kitchen\":{\"surface\":true},\"kitchen_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"living_room\":{\"surface\":true},\"mug\":{\"portable\":true},\"sideboard\":{\"at\":\"bedroom\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"speaker\":{\"at\":\"kitchen\",\"on\":false,\"switchable\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "Make sure Lee receives beet in person, then At the end I need bin closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": "mug",
    "location": "kitchen",
    "objects": {
      "Lee": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "beet": {
        "at": "bin",
        "portable": true,
        "sliceable": true
      },
      "bin": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "kitchen": {
        "surface": true
      },
      "kitchen_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "portable": true
      },
      "sideboard": {
        "at": "bedroom",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "speaker": {
        "at": "kitchen",
        "on": false,
        "switchable": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "beet": {
        "at": "Lee"
      },
      "bin": {
        "open": false
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Lee",
        "target": "beet"
      },
      {
        "action": "close",
        "target": "bin"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "Make sure Lee receives beet in person, then At the end I need bin closed.",
    "plan": [
      {
        "action": "place_on",
        "receptacle": "kitchen",
        "step": 1,
        "target": "mug"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 3,
        "target": "bin"
      },
      {
        "action": "pick_up",
        "step": 4,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 5,
        "target": "kitchen"
      },
      {
        "action": "hand_over",
        "receptacle": "Lee",
        "step": 6,
        "target": "beet"
      },
      {
        "action": "navigate_to",
        "step": 7,
        "target": "living_room"
      },
      {
        "action": "close",
        "step": 8,
        "target": "bin"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"Make sure Lee receives beet in person, then At the end I need bin closed.\",\"plan\":[{\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"bin\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"kitchen\"},{\"action\":\"hand_over\",\"receptacle\":\"Lee\",\"step\":5,\"target\":\"beet\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"close\",\"step\":7,\"target\":\"bin\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.9333333333333333,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "en",
  "category": "closed_container",
  "id": "33c504146bf0924a8bb0d16bf8c38c3891ef12ed4a5e193d6e4e9646c9089e4b",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"study\",\"objects\":{\"Lee\":{\"at\":\"kitchen\",\"person\":true},\"bedroom\":{\"surface\":true},\"cabinet\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"cucumber\":{\"at\":\"cabinet\",\"portable\":true,\"sliceable\":true},\"kitchen\":{\"surface\":true},\"living_room\":{\"surface\":true},\"mug\":{\"at\":\"living_room\",\"portable\":true},\"radio\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"sideboard\":{\"at\":\"bedroom\",\"surface\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "I need cucumber ready in slices, then At the end I need cabinet closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "study",
    "objects": {
      "Lee": {
        "at": "kitchen",
        "person": true
      },
      "bedroom": {
        "surface": true
      },
      "cabinet": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "cucumber": {
        "at": "cabinet",
        "portable": true,
        "sliceable": true
      },
      "kitchen": {
        "surface": true
      },
      "living_room": {
        "surface": true
      },
      "mug": {
        "at": "living_room",
        "portable": true
      },
      "radio": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "sideboard": {
        "at": "bedroom",
        "surface": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "cabinet": {
        "open": false
      },
      "cucumber": {
        "sliced": true
      }
    },
    "ordered_actions": [
      {
        "action": "slice",
        "target": "cucumber"
      },
      {
        "action": "close",
        "target": "cabinet"
      }
    ]
  },
  "reference": {
    "feasible": true,
    "goal": "I need cucumber ready in slices, then At the end I need cabinet closed.",
    "plan": [
      {
        "action": "pick_up",
        "step": 1,
        "target": "chef_knife"
      },
      {
        "action": "navigate_to",
        "step": 2,
        "target": "living_room"
      },
      {
        "action": "open",
        "step": 3,
        "target": "cabinet"
      },
      {
        "action": "slice",
        "step": 4,
        "target": "cucumber"
      },
      {
        "action": "close",
        "step": 5,
        "target": "cabinet"
      }
    ]
  },
  "output": "{\"feasible\":true,\"goal\":\"I need cucumber ready in slices, then At the end I need cabinet closed.\",\"plan\":[{\"action\":\"pick_up\",\"step\":1,\"target\":\"cucumber\"},{\"action\":\"navigate_to\",\"step\":2,\"target\":\"bedroom\"},{\"action\":\"open\",\"step\":3,\"target\":\"cabinet\"},{\"action\":\"slice\",\"step\":4,\"target\":\"cucumber\"},{\"action\":\"close\",\"step\":5,\"target\":\"cabinet\"}]}",
  "scores": {
    "json_valid": true,
    "executable": false,
    "step_f1": 0.6,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

```json
{
  "language": "en",
  "category": "json_syntax",
  "id": "7df8394258c06eb4af79167999b0d171586b5a742eb21773b44a740242c92cf9",
  "messages": [
    {
      "content": "Plan for a single-gripper robot. Return JSON with feasible, goal and plan. For an impossible task give a reason and empty plan. Skills: navigate_to, pick_up, place_on, open, close, toggle_on, toggle_off, slice, clean, hand_over, inspect\n{\"held\":null,\"location\":\"bedroom\",\"objects\":{\"bedroom\":{\"surface\":true},\"chef_knife\":{\"at\":\"study\",\"portable\":true,\"tool\":\"knife\"},\"counter\":{\"at\":\"bedroom\",\"surface\":true},\"kitchen\":{\"surface\":true},\"lamp\":{\"at\":\"bedroom\",\"on\":true,\"switchable\":true},\"living_room\":{\"surface\":true},\"locker\":{\"at\":\"living_room\",\"container\":true,\"open\":false},\"mug\":{\"at\":\"bedroom\",\"portable\":true},\"pepper\":{\"at\":\"locker\",\"portable\":true,\"sliceable\":true},\"sink\":{\"room\":\"kitchen\",\"sink\":true,\"surface\":true},\"study\":{\"surface\":true}}}",
      "role": "system"
    },
    {
      "content": "Make sure Mei receives pepper in person, then At the end I need locker closed.",
      "role": "user"
    }
  ],
  "scene": {
    "held": null,
    "location": "bedroom",
    "objects": {
      "bedroom": {
        "surface": true
      },
      "chef_knife": {
        "at": "study",
        "portable": true,
        "tool": "knife"
      },
      "counter": {
        "at": "bedroom",
        "surface": true
      },
      "kitchen": {
        "surface": true
      },
      "lamp": {
        "at": "bedroom",
        "on": true,
        "switchable": true
      },
      "living_room": {
        "surface": true
      },
      "locker": {
        "at": "living_room",
        "container": true,
        "open": false
      },
      "mug": {
        "at": "bedroom",
        "portable": true
      },
      "pepper": {
        "at": "locker",
        "portable": true,
        "sliceable": true
      },
      "sink": {
        "room": "kitchen",
        "sink": true,
        "surface": true
      },
      "study": {
        "surface": true
      }
    }
  },
  "goal_state": {
    "objects": {
      "locker": {
        "open": false
      },
      "pepper": {
        "at": "Mei"
      }
    },
    "ordered_actions": [
      {
        "action": "hand_over",
        "receptacle": "Mei",
        "target": "pepper"
      },
      {
        "action": "close",
        "target": "locker"
      }
    ]
  },
  "reference": {
    "feasible": false,
    "plan": [],
    "reason": "Mei is absent."
  },
  "output": "{\"feasible\":false,\"plan\":[],\"reason\":\"Mei receives pepper in person, then At the end I need locker closed.\",\"action\":\"navigate_to\",\"step\":1,\"target\":\"living_room\"},{\"action\":\"open\",\"step\":2,\"target\":\"locker\"},{\"action\":\"pick_up\",\"step\":3,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":4,\"target\":\"study\"},{\"action\":\"hand_over\",\"receptacle\":\"Mei\",\"step\":5,\"target\":\"pepper\"},{\"action\":\"navigate_to\",\"step\":6,\"target\":\"living_room\"},{\"action\":\"close\",\"step\":7,\"target\":\"locker\"}]}",
  "scores": {
    "json_valid": false,
    "executable": false,
    "step_f1": 0.0,
    "refusal_correct": false
  },
  "model": "Embodied-DPO"
}
```

## 补充实验

### RoPE 长度外推

| 上下文 | EN PPL | ZH PPL |
| --- | --- | --- |
| 2048 | 14.031 | 19.497 |
| 4096 | 24.484 | 56.022 |

### 退火与 Soup 变化

| 指标 | 7.5B | Final | Final-Soup | Final − 7.5B | Soup − Final |
| --- | --- | --- | --- | --- | --- |
| EN BPB ↓ | 0.88469 | 0.8522 | 0.8522 | -0.03249 | 0 |
| ZH BPB ↓ | 1.0533 | 1.0044 | 1.0044 | -0.048916 | 0 |
| WikiText-2 PPL ↓ | 31.546 | 25.756 | 25.756 | -5.7903 | 0 |
| LAMBADA | 0.30041 | 0.31438 | 0.31438 | 0.013972 | 0 |
| HellaSwag | 0.37562 | 0.39434 | 0.39434 | 0.018721 | 0 |
| PIQA | 0.64962 | 0.65397 | 0.65397 | 0.0043526 | 0 |
| WinoGrande | 0.51381 | 0.50276 | 0.50276 | -0.01105 | 0 |
| ARC-E | 0.50758 | 0.56229 | 0.56229 | 0.054714 | 0 |
| ARC-C | 0.27645 | 0.30034 | 0.30034 | 0.023891 | 0 |
| MMLU (5) | 0.26656 | 0.2672 | 0.2672 | 0.00064093 | 0 |
| C-Eval (5) | 0.25929 | 0.24889 | 0.24889 | -0.010401 | 0 |
| CMMLU (5) | 0.24823 | 0.24616 | 0.24616 | -0.0020722 | 0 |

| Soup 权重 | EN BPB | ZH BPB | 均值 |
| --- | --- | --- | --- |
| [0.2, 0.2, 0.2, 0.2, 0.2] | 0.86257 | 1.0172 | 0.93987 |
| [0.0, 0.0, 0.0, 0.5, 0.5] | 0.86217 | 1.0166 | 0.93937 |
| [0.0, 0.0, 0.3333333333333333, 0.3333333333333333, 0.3333333333333333] | 0.86228 | 1.0167 | 0.93951 |
| [0.05, 0.1, 0.15, 0.3, 0.4] | 0.86224 | 1.0167 | 0.93948 |
| [0.1, 0.1, 0.1, 0.1, 0.6] | 0.86222 | 1.0167 | 0.93945 |
| [0.05, 0.05, 0.05, 0.05, 0.8] | 0.86213 | 1.0165 | 0.93933 |
| [0.0, 0.0, 0.0, 0.0, 1.0] | 0.8621 | 1.0165 | 0.93928 |

### 具身失败归因（题数）

| 模型 | 题数 | json_syntax | invalid_schema | hallucinated_object | closed_container | single_hand_conflict | missing_precondition_or_tool | infeasible_task_executed | incorrect_refusal | goal_not_met | incorrect_action_order |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Final-Soup | 500 | 500 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Chat-SFT | 500 | 488 | 12 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Embodied-Full | 500 | 3 | 0 | 2 | 5 | 6 | 57 | 1 | 0 | 56 | 0 |
| Embodied-LoRA | 500 | 1 | 0 | 0 | 8 | 6 | 55 | 1 | 0 | 44 | 0 |
| Embodied-DPO | 500 | 1 | 0 | 0 | 3 | 5 | 39 | 0 | 0 | 64 | 0 |
