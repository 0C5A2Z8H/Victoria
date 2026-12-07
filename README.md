# Victoria (`Victoria-594M`)

从零构建的 **594M 参数中英双语自回归与具身任务规划大语言模型**（单卡 NVIDIA RTX 6000D 全流程实证）。

- **技术报告（LaTeX / PDF）**：[report/Victoria-594M_HW3_Report.pdf](report/Victoria-594M_HW3_Report.pdf)（源码见 [report/latex/main.tex](report/latex/main.tex)）
- **HuggingFace 对齐权重（主力发布）**：[Leon-Zhao408/Victoria-594M-Embodied-DPO](https://huggingface.co/Leon-Zhao408/Victoria-594M-Embodied-DPO)
- **HuggingFace 预训练基座**：[Leon-Zhao408/Victoria-594M-Base](https://huggingface.co/Leon-Zhao408/Victoria-594M-Base)
- **完整实验汇总与 168 格实测数据**：[outputs/FINAL_METRICS_REPORT.md](outputs/FINAL_METRICS_REPORT.md) · [outputs/benchmark_summary.json](outputs/benchmark_summary.json)

---

## 核心特性与实测成绩

1. **现代 Decoder-Only 架构（593.84M 参数，530.92M 非嵌入）**
   - 30 层 Transformer，`d_model=1280`，**GQA 20:4**（`d_head=64`，KV-Cache 显存压缩 5×），**Pre-RMSNorm + QK-Norm**，**RoPE ($\theta=10^5$)**，**SwiGLU (`d_ff=3584`)**，词表权重共享（**49,152 自研双语 BPE**，英文 4.35 B/tok，中文 4.28 B/tok，中文压缩比 GPT-2 提升 **3.07×**）。
   - 同数据 123M 消融对比 Classic GPT-2：EN/ZH 验证集 BPB 分别降低 **0.126 / 0.168**，HellaSwag +5.5%，ARC-Easy +6.3%。
2. **10.11B Tokens FP8 WSD 预训练（全程 0 NaN）**
   - `torchao` FP8 + `torch.compile` + Liger Fused Linear Cross-Entropy：较 BF16 提速 **1.213×**（20,311 tok/s），显存降低 **25.6%**（44.4 GB）。
   - 两阶段去污染 WSD 课程（8.09B Phase A + 2.02B Phase B 退火，$D/N_{\text{non-emb}}=19.05$，138.4 净训练步小时）。
   - 14 模型 × 12 任务离线基准：**EN BPB 0.852**（优于 `gpt2-medium`、`pythia-410m`、`gpt2-large`），**ZH BPB 1.004**（大幅领先全部 4 个英文公开基线并逼近 18T 语料的 `Qwen2.5-0.5B`），**ARC-Easy 56.2%**、**ARC-Challenge 30.0%**。
3. **三阶段具身对齐与强 KL/NLL 锚定 DPO**
   - 200k 双语 Chat-SFT → 22k 具身规划 + 5.5k 通用回放（Full vs LoRA `r=32`，仅 3.55% 参数的 LoRA 在 500 题 OOD 上以 73.72% 反超全参的 70.70%）→ 在线难负例偏好挖掘（1,935 对）+ 强 KL/NLL 锚定 DPO（$\beta=1.0, \lambda_{\text{NLL}}=10, \text{lr}=10^{-7}$）。

| 模型阶段 | 可训参数占比 | JSON 合法率 | 可执行率 (430 OOD) | Step F1 | 拒答准确率 (70 OOD) | 9 项通用均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Victoria-594M-Base` (Final-Soup) | — | 0.0% | 0.00% | 0.00% | 0.00% | 38.78% |
| `Victoria-594M-Chat-SFT` | 100% | 0.0% | 0.00% | 0.00% | 0.00% | 38.93% |
| `Victoria-594M-Embodied-Full` | 100% | 99.4% | 70.70% | 88.63% | 94.29% | **39.14%** |
| `Victoria-594M-Embodied-LoRA` | **3.55%** | **99.8%** | 73.72% | **89.58%** | 97.14% | 38.78% |
| **`Victoria-594M-Embodied-DPO`** | 100% | **99.8%** | **74.19%** | 88.45% | **98.57%** | 38.90% (+0.12%) |

> 在 500 题严格 OOD 具身测试集上，`Victoria-594M-Embodied-DPO` 取得全场最低总错题（112 题）、**0 例物体幻觉**、**0 例危险执行不可行任务**，且 9 项通用基准零遗忘。

---

## 快速使用（HuggingFace 一键加载）

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "Leon-Zhao408/Victoria-594M-Embodied-DPO"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, torch_dtype=torch.bfloat16
).to("cuda").eval()

messages = [{"role": "user", "content": "为什么把湿毛巾摊开后，它会干得更快？"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

---

## 本地环境与复现指南

项目使用 Python 3.11 与支持 SM120 的 CUDA PyTorch（详尽工程规格见 [PLAN.md](PLAN.md)）。

```bash
conda env create -f environment.yml
conda activate llm-scratch
CUDA_VISIBLE_DEVICES="" python -m pytest -q && ruff check .
```

### 全流程核心入口

```bash
# 1. 双语数据分片与 BPE 分词器（数据源配比与固定版本见 configs/datasets.yaml）
python -m src.data.prepare_shards --a-tokens 2000000000
python -m src.tokenizer.inspect_tokenizer

# 2. 123M 同数据架构消融与 594M FP8/BF16 200 步稳定性探针
python -m scripts.run_ablation
python -m scripts.compare_precision --stability-only

# 3. 594M 10.11B Tokens FP8 WSD 主预训练
python -m src.training.trainer_pretrain

# 4. Model Soup + Chat-SFT + Embodied Full/LoRA + On-Policy DPO
python -m scripts.run_posttrain --device cuda

# 5. 全量 14×12 离线基准与 500 题具身 OOD 评测、报告与矢量图重绘
python -m scripts.run_all_benchmarks --device cuda --batch-size auto
python -m scripts.generate_final_report --sample-chat-checkpoint checkpoints/posttrain/Embodied-DPO/final.pt --device cuda
CUDA_VISIBLE_DEVICES="" python -m scripts.plot_paper_figures

# 6. 命令行对话 / 具身规划交互与 Gradio 5 模型对比 Demo
CUDA_VISIBLE_DEVICES=0 python -m src.inference.chat_cli --checkpoint checkpoints/posttrain/Embodied-DPO/final.pt --mode chat --device cuda
CUDA_VISIBLE_DEVICES=0 python -m src.inference.web_demo --dpo checkpoints/posttrain/Embodied-DPO/final.pt --device cuda
```

### 公开数据集来源

所有训练与评测语料均为公开数据集（固定版本号与配比见 [configs/datasets.yaml](configs/datasets.yaml)）：
- 预训练：[FineWeb-Edu 100BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[Cosmopedia-v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)、[OpenCSG 中文教育语料 v2](https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2)、[Wikipedia 20231101 EN/ZH](https://huggingface.co/datasets/wikimedia/wikipedia)
- 指令微调：[SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)、[Magpie-Qwen2-Pro-200K-Chinese](https://huggingface.co/datasets/Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese)、[BELLE 0.5M CN](https://huggingface.co/datasets/BelleGroup/train_0.5M_CN)
