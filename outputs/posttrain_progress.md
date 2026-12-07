# 后训练接力进度

Stage 2 验证胜出模型为 Embodied-LoRA。后训练已完成，等待人工检视。

- **Soup** · complete · {"weights": [0.0, 0.0, 0.0, 0.0, 1.0], "en_bpb": 0.862096646091416, "zh_bpb": 1.0164647955870945, "mean_bpb": 0.9392807208392553}
- **Chat-SFT** · complete · {"step": 6250, "loss": 1.1989946972537135, "val_loss": 1.2632651945331783, "trainable_fraction": 1.0, "peak_memory_bytes": 42102116352, "best_step": 6250, "best_val_loss": 1.2632651945331783}
- **Embodied-Full** · complete · {"step": 1720, "loss": 0.43304982951679716, "val_loss": 0.009750082752825072, "trainable_fraction": 1.0, "peak_memory_bytes": 42073776640, "best_step": 1720, "best_val_loss": 0.009750082752825072}
- **Embodied-LoRA** · complete · {"step": 1720, "loss": 0.4577208568762544, "val_loss": 0.006658681122888618, "trainable_fraction": 0.035524215007982966, "peak_memory_bytes": 44397296128, "best_step": 1720, "best_val_loss": 0.006658681122888618}
- **Embodied-Full validation** · complete · {"executable": 0.7883720930232558, "refusal_correct": 0.9857142857142858, "step_f1": 0.947526593976537, "json_valid": 1.0}
- **Embodied-LoRA validation** · complete · {"executable": 0.8232558139534883, "refusal_correct": 0.9857142857142858, "step_f1": 0.9551129569219974, "json_valid": 1.0}
- **Preference pairs** · complete · {"pairs": 1935}
- **Embodied-DPO** · complete · {"step": 115, "loss": 0.1477034581559045, "val_loss": 0.22687672090130984, "val_reward_margin": 3.226717388507017, "val_accuracy": 0.9381443298969072, "trainable_fraction": 1.0, "peak_memory_bytes": 20315342336, "best_step": 115, "best_val_loss": 0.22687672090130984}
