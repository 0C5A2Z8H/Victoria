# HW3: 从零构建中英双语小参数大模型（Embodied-GPT）工程实施方案

> **文档定位**：本文件为面向自动化编程代理（Codex）与开发者可直接执行的工程规格书。项目目标是在 **2026-12-07 24:00 DDL 前（全部训练于北京时间 12 月 7 日 08:00 前结束，主预训练墙钟预算 155 小时）**，在本地 RTX 6000D 工作站上从零完成一个**性能优先、可复现、达到开源水准**的中英双语小参数 GPT 模型（594M），覆盖 **Pretrain → WSD 高密度退火 + Model Soup → Chat SFT → Embodied SFT (Full vs LoRA) → 轻量 DPO** 完整链路，并输出标准化的参数量与核心能力 Benchmark 汇报，用于课程作业高分交付与个人 GitHub 开源。


## 已确认的实施口径（2026-11-30）

- Git 使用 SSH 远端和仓库局部提交身份。阶段提交保存在本地。
- 已验收约 2B Phase A tokens、中英文各 10M 验证 tokens。594M 精度定档后按训练目标的 105% 备料。B 的 FineWeb-Edu、Cosmopedia-v2、中文教育、Wikipedia 占比分别为 50%、12%、34%、4%，维基英中各占 2%。
- 扩量按源文件顺序流式处理。A/B 分目录写入，提交一个输入文件后更新来源游标。大语料使用 Parquet LFS 摘要、原子替换、分片字节数和分词器签名。评测题目指纹用于预训练 B 和 Stage 1 指令数据。
- 主预训练预算 155 小时，预留 10% 验证与存盘，有效训练 139.5 小时。全部训练含微调须在北京时间 2026-12-07 08:00 前结束。
- 取得停服确认后实测优化后的 594M BF16、594M FP8、411M BF16；每档 eager 选可整除 256 的 micro-batch，只编译一次，预热后稳态计时 150 秒至完整步边界。以实测速率计算 `D/N_non_emb`，优先考察 594M 的 18–20× 区间。594M FP8 相对本轮同档 BF16 超过 1.2× 后，用相同初始化、相同序列各运行 200 步（micro=4，每步 8192 tokens）。两组 loss 和梯度范数须全程有限，末 20 步平均 loss 绝对差 ≤0.03，全程裁剪前峰值梯度范数比 FP8/BF16 ≤2。
- 主模型选用 594M。稳定性通过后锁定 FP8，否则锁定 BF16，按对应吞吐量和净卡时备齐各阶段额外 5% 的分片。旧的 411M 选型记录仅作历史参考。本次确认停服后，vLLM 保持关闭直至用户通知恢复。本次已获连续执行授权。消融完成、A/B 含余量的分片验收、主训练回归和两步冒烟通过后自动衔接主预训练。
- 经典与现代 123M 消融各用同一段 350,000,000 tokens，现代档 `d_ff=2432`，两组总时限 3 小时。
- Phase 2–7 采用 nanoGPT 式直接、可读的研究代码。测试集中于续训与 A/B 退火切换、有限梯度及裁剪、assistant 掩码、KV-cache 与 LoRA 合并等价性、DPO 偏好方向和具身状态机逻辑。

- 本轮主预训练期间仅执行 CPU 数据准备、离线预热和微型模型验收。命令显式屏蔽 GPU，重任务使用 nice 10，下载及处理最多 12 个 worker。逐包抽查最后五个完整训练步，目标 19,500 tokens/s，熔断线 16,000。
- Stage 1 固定 SmolTalk / Magpie-Qwen2-Pro / BELLE 的 revision 和源文件摘要。训练各取 110,000 / 81,000 / 9,000 条，独立验证集各取 1,100 / 810 / 90 条。Stage 2 使用 22,000 条具身训练和 5,500 条通用回放，验证与测试各 500 条，独立 DPO 池 4,000 条。具身四个分区各含 14% 不可行任务，房间布局、物体组合和自然语言模板按分区保留。
- Snapshot Averaging 在 CPU 上混合 soup-01 至 soup-04 与 final 五份权重，比较等权与网格加权候选，按英中验证 BPB 的算术平均择优。Stage 2 Full 和 LoRA 共用 Chat-SFT 起点；在平衡的 500 条验证样本上按可执行率、拒答正确率、Step F1、JSON 合法率依次择优，完全同分取 Full。胜出模型按题生成 4 个候选，DPO 使用缓存的 reference logps、β=0.1 和 chosen NLL 权重 0.1。
- 通用轨迹按实际快照 2.5B / 5B / 7.5B / Final / Final-Soup 汇报。全部列名展开后为 **14 模型 × 12 项 = 168 格**，含 2 项跨词表 BPB、10 项 lm-eval。所有模型使用同一批解码的 EN / ZH 验证文档，BPB 分母为原 UTF-8 字节数。五个本地模型另做 500 题具身测试。
- 接力启动须经人工确认，PID 退出后核验末步事件、验证与快照。DPO 验收后控制器停止，人工检视进度报告后单独启动离线评测。正式推理、评测、导出的数值和发布目录随真实模型生成。

---

## 1. 硬件环境与算力安排

### 1.1 宿主机实测配置
- **GPU**：1× NVIDIA RTX 6000D（Blackwell 架构，85.6 GB GDDR7 VRAM，2430 MHz Boost，450W TDP，Driver 580.178.04，CUDA 13.0）
- **CPU / 内存**：48 核 CPU / 123 GiB RAM
- **存储**：`/data` 为独立 3.6 TB NVMe SSD（剩余 3.4 TB），项目位于 `/data/projects/coursework/embodied-ai/hw3-llm-from-scratch`（软链接 `~/projects/coursework/embodied-ai/hw3-llm-from-scratch`）
- **Conda 根目录**：`/data/miniconda3`
- **网络**：Clash Verge TUN 模式已畅通，支持直连 HuggingFace 与 ModelScope

### 1.2 显存独占切换（训练前必做）
当前宿主机运行着 3 个占用约 79.5 GB 显存的 vLLM 容器。**在执行吞吐校准、消融实验、预训练、微调及大模型评测前，取得本次停服确认后停止它们以独占显存；后续各阶段保持关闭，实验收尾并收到用户通知后恢复**：

```bash
# 释放显存（训练前）
docker stop agv-vllm-llm agv-vllm-rerank agv-vllm-embed
nvidia-smi  # 确认可用显存 > 80 GiB

# 恢复服务（实验收尾且用户通知恢复后）
docker start agv-vllm-embed agv-vllm-rerank agv-vllm-llm
```

---

## 2. 工程基础设施（环境与 Git 开源规范）

### 2.1 独立 Conda 环境：`llm-scratch`
- **环境路径**：`/data/miniconda3/envs/llm-scratch`
- **Python 版本**：`3.11`
- **PyTorch 安装注意（Blackwell `sm_120` 兼容）**：
  - 必须安装支持 Blackwell 架构的 PyTorch 版本（`torch >= 2.7`，`cu128` 或 `cu130` wheel，切勿使用旧版 `cu121`/`cu124`）。
  - 可选安装 `torchao` 用于 Phase 2 的 Blackwell FP8 加速探测（提速须 >1.2× 且通过上述稳定性对照，否则回退原生 `bfloat16`）。
  - 安装后必须运行冒烟检验：验证 `torch.cuda.is_available() == True`、`torch.cuda.is_bf16_supported() == True`、BF16 矩阵乘与 `F.scaled_dot_product_attention` 均正常运行无报错。
- **核心依赖清单（写入 `requirements.txt` 与 `environment.yml`）**：
  - 核心：`torch`, `numpy`, `pyyaml`, `tqdm`, `safetensors`（可选 `torchao`）
  - 分词与数据：`tokenizers`, `datasets`, `huggingface_hub`, `modelscope`（备用镜像）, `pyarrow`
  - 评测：`lm-eval`（`lm-evaluation-harness` 最新稳定版）, `transformers`, `accelerate`（用于将自研模型封装为标准 HF 接口对接 `lm-eval`）
  - 监控与可视化：`tensorboard`, `matplotlib`, `pandas`
  - 推理展示：`gradio`
  - 开发与测试：`pytest`, `ruff`

### 2.2 独立 Git 仓库与开源规范
- **仓库位置**：直接在 `/data/projects/coursework/embodied-ai/hw3-llm-from-scratch` 内执行 `git init -b main`（作为独立开源仓库，而非挂在 `coursework/` 上层）。
- **开源协议**：根目录下创建 `LICENSE`（MIT License）。
- **`.gitignore` 强约束**（严禁将大文件、缓存或敏感信息提交到 Git）：
  - 忽略 `data/raw/`, `data/processed/`, `checkpoints/`, `outputs/tb/`, `*.pt`, `*.pth`, `*.bin`, `*.safetensors`, `*.npy`, `*.memmap`, `*.parquet`, `__pycache__/`, `.pytest_cache/`
  - 保留可追踪的轻量产物：`configs/`, `src/`, `scripts/`, `tests/`, `outputs/benchmark_summary.*`, `outputs/FINAL_METRICS_REPORT.md`, `report/figures/*.png`, `README.md`
- **提交规范**：按阶段做清晰语义化 commit（`chore:`, `feat:`, `exp:`, `eval:`, `docs:`）。
- **数据可复现规范**：在 `README.md` 与 `configs/datasets.yaml` 中完整记录所有公开数据集的原始 HuggingFace / ModelScope URL、版本/子集名、采样配比与下载脚本（不上传大型原始数据集）。

---

## 3. 模型架构与参数量设计

### 3.1 主力架构：Modern Decoder-only GPT（Qwen3 / Llama-3 风格）
所有核心模块必须**从零使用 PyTorch 原生实现**（不调用 `transformers` 现成模型主体），并通过统一配置类 `GPTConfig` 支持开关切换：

- **归一化**：`Pre-RMSNorm`（`eps=1e-6`）
- **位置编码**：`RoPE`（Rotary Position Embedding，默认 `rope_theta=100000.0`，支持长上下文平滑外推）
- **注意力机制**：`GQA`（Grouped Query Attention） + **`QK-Norm`**（对 Query 和 Key 做 RMSNorm，显著防止长时间预训练中的 Attention Logit 爆炸）+ `F.scaled_dot_product_attention(..., is_causal=True)`（自动调用 FlashAttention / Memory-Efficient kernel）
- **前馈网络**：`SwiGLU`（无 bias，所有隐藏维对齐到 64/128 的倍数以最大化 Blackwell Tensor Core 吞吐）
- **词嵌入**：输入 Embedding 与输出 LM Head **权重共享（Weight Tying）**，线性层默认 `bias=False`
- **推理加速**：原生实现逐层 `KVCache` 支持流式自回归生成

### 3.2 主模型与历史对照规格

> 选型使用优化后的同轮实测数据。594M 的非嵌入参数为 530,923,520，411M 为 360,780,800。按 `tokens/s × 139.5 × 3600` 计算预计 tokens，除以各自非嵌入参数量后比较。表中保留 758M 的历史架构规格。

| 配置项 | 主模型 `modern-600m`（FP8） | 历史对照 `modern-760m` | 架构消融基线 `gpt2-123m` / `modern-123m` |
| :--- | :---: | :---: | :---: |
| 架构类型 | Modern GPT | Modern GPT | Classic GPT-2 vs Modern GPT |
| 词表大小 `vocab_size` | `49,152`（128 倍数） | `49,152`（128 倍数） | `49,152` |
| 上下文长度 `max_seq_len` | `2048` | `2048` | `1024` |
| 隐藏维度 `d_model` | `1280` | `1536` | `768` |
| 层数 `n_layers` | `30` | `28` | `12` |
| Q 注意力头 `n_heads` | `20` (`head_dim=64`) | `24` (`head_dim=64`) | `12` (`head_dim=64`) |
| KV 注意力头 `n_kv_heads` | `4`（GQA 5:1） | `4`（GQA 6:1） | `12` (MHA) / `4` (GQA) |
| FFN 中间维 `d_ff` | `3584`（SwiGLU） | `4096`（SwiGLU） | `3072` (GELU) / `2432` (SwiGLU) |
| 词嵌入共享 `tie_embeddings` | `True` | `True` | `True` |
| Embedding 参数量 | `62.91 M` | `75.50 M` | `38.54 M / 37.75 M` |
| Transformer 主干参数量 | `530.92 M` | `682.70 M` | `85.06 M` / `86.14 M` |
| **总参数量（精确）** | **~594.0 M (~0.6B)** | **~758.2 M (~0.76B)** | **123.59 M / 123.88 M** |
| **非嵌入参数量** | **~531.0 M (89.4%)** | **~682.7 M (90.0%)** | **85.06 M / 86.14 M** |
| 目标预训练 Token 数 | **10,113,864,045** | 历史对照 | **0.35B tokens / 组** |
| $D / N_{\text{non-emb}}$（缩放比） | **19.05×** | 历史对照 | **~4.1×** |
| 权重+梯度+AdamW 显存 | ~9.5 GB（余 ~70 GB 给大 Batch） | ~12.1 GB（余 ~68 GB 给大 Batch） | ~2.0 GB |

> **关键要求**：代码需提供 `scripts/count_params.py`，精确打印总参数量、非嵌入参数量、各子模块（Embedding / Attention / MLP / Norm）参数占比及单 token 理论 FLOPs，自动汇总到最终汇报。

### 3.3 经典 GPT-2 vs 现代 GPT 短时消融对照（加分实验）
- 通过 `GPTConfig.arch_type in {"classic_gpt2", "modern_gpt"}` 在同一套模型代码中切换：
  - `classic_gpt2`：Learned Absolute Positional Embedding + LayerNorm + MHA + GELU FFN + Bias
  - `modern_gpt`：RoPE + Pre-RMSNorm + GQA + QK-Norm + SwiGLU + No-Bias
- 使用**完全相同的自训 48k 分词器、完全相同的 0.35B tokens 双语切片、相近参数量（~123M）与完全相同的超参预算**，两组合计 ≤ 3 小时。
- 产出对比指标：EN/ZH Validation Loss & BPB 曲线、训练吞吐（tokens/s）、核心 Benchmark（HellaSwag / PIQA / ARC-Easy / C-Eval）对比表。

---

## 4. 分词器与中英双语两阶段课程数据管线

### 4.1 从零训练定制双语 Byte-level BPE 分词器
- **实现位置**：`src/tokenizer/train_tokenizer.py`、`src/tokenizer/inspect_tokenizer.py`
- **算法**：基于 Rust 后端 `tokenizers` 从零训练 Byte-level BPE（带数字拆位与正则预分词，参考 GPT-4/Qwen 风格，避免数字粘连并保障零 `<unk>`）。
- **词表规模**：`49,152`（同时满足 `49152 < 65535`，预处理后的 token shard 可直接存为 **`uint16`**，磁盘占用与 I/O 带宽直接减半！）。
- **特殊 Token 设计（ChatML 规范）**：
  - `0: <|endoftext|>`（文档分隔 / EOS）
  - `1: <|pad|>`
  - `2: <|im_start|>`
  - `3: <|im_end|>`
  - `4..15`: 预留特殊 token（如 `<|system|>`, `<|user|>`, `<|assistant|>`, `<|plan|>` 等）
- **训练语料**：从清洗后的预训练语料中按 **55% 英文 + 45% 中文** 均匀抽样约 **2 GB** 纯文本（48 核 CPU 约 3–5 分钟完成）。
- **导出格式**：保存为标准 HuggingFace `PreTrainedTokenizerFast` 目录（`checkpoints/tokenizer/`），并输出压缩率测试报告（中英文 chars/token、bytes/token 对比 GPT-2 tokenizer，验证中文压缩效率提升 2.5× 以上）。

### 4.2 两阶段课程预训练语料配比（65% 英文 + 35% 中文，高知识密度优先）
优先选择清洗彻底、知识密度高、公开可下载的权威开源语料（下载脚本支持断点续传、流式按需切片与 HF/ModelScope 自动切换；主模型获确认后按训练器的 80% / 20% 步数预算各多备 5%）：

| 阶段 | 语言 | 推荐公开数据集 | 占比 | 作用与涨分机制 |
| :--- | :---: | :--- | :---: | :--- |
| **Phase A：主体预训练（前 80% tokens，Stable LR）** | 英文 | `HuggingFaceFW/fineweb-edu`（`sample-100BT` 流式切片，优先 `int_score >= 3`） | ~60% | 高质量教育网页语料，全面奠定 HellaSwag / PIQA / WinoGrande / ARC 基础 |
| **Phase A：主体预训练（前 80% tokens，Stable LR）** | 英文 | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2` 精选切片) | ~5% | 合成教科书与概念讲解，提前注入结构化学科知识 |
| **Phase A：主体预训练（前 80% tokens，Stable LR）** | 中文 | `opencsg/chinese-fineweb-edu-v2`（或 `BAAI/CCI3-HQ` / `TeleAI/Chinese-FineWeb-Edu`） | ~35% | 高质量中文教育与百科文本，奠定 C-Eval / CMMLU 与中文流畅表达 |
| **Phase B：高密度退火（最后 20% tokens，WSD Decay）** | 英文 | `FineWeb-Edu` 最高分切片（`int_score >= 4`）+ `Cosmopedia-v2`（教科书/问答）+ 少量 `Wikipedia-EN` | ~62% | 学习率衰减期提高教科书/百科/知识问答密度，显著拉升 **ARC / MMLU / HellaSwag** |
| **Phase B：高密度退火（最后 20% tokens，WSD Decay）** | 中文 | 中文高质量教育高分切片 + `Wikipedia-ZH` + 精选中文百科/STEM 科普文本（**严禁混入任何评测集**） | ~38% | 在退火阶段拉升 **C-Eval / CMMLU** 约 +3~6 个百分点 |

### 4.3 高效数据存储与防污染设计
- **二进制 Shard 格式**：多进程（32–48 workers）分词后打包为连续 `uint16` `.bin` 分片（每个分片约 100M tokens，~200 MB），`Phase A` 与 `Phase B` 分目录存储，文档间插入 `<|endoftext|>`，训练时用 `np.memmap` 零拷贝采样。
- **固定留出验证集**：切分独立、永不参与训练的 `val_en.bin`（~10M tokens）与 `val_zh.bin`（~10M tokens），全周期监控英文/中文 Val Loss 与 **BPB（Bits-Per-Byte）**。
- **数据来源清单**：自动生成 `configs/datasets.yaml` 记录精确数据集 ID、公开 URL、过滤规则、样本数与 Token 统计（供报告引用）。

---

## 5. 预训练超参、Blackwell 加速与 Model Soup

### 5.1 优化后吞吐探针

停服获批后运行 `python -m scripts.compare_precision`，三档使用同一训练器、固定序列长度 2048、每步 524,288 tokens、相同数据顺序。程序将每档 micro-batch、峰值显存、吞吐、参考峰值 MFU、139.5 小时预计 tokens 与充分度写入 `outputs/optimized_probe.json`。精度对照和选型执行上文已确认口径。

### 5.2 主预训练优化器与 WSD 调度（防 DDL 风险设计）
- **混合精度与算子融合**：原生 `torch.bfloat16`（或经验证的 FP8）+ `torch.compile(model)` + `AdamW(..., fused=True)` + PyTorch SDPA (FlashAttention)
- **全局有效 Batch Size**：`~524,288 tokens/step`（`256` × `2048`，视吞吐可提升至 `~1M tokens/step` 用于 760M 档）
- **优化器**：AdamW，`beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.1`（1D 参数如 RMSNorm / Embedding 不加 weight decay），梯度裁剪 `max_grad_norm=1.0`
- **学习率（WSD：Warmup-Stable-Decay）**：
  - `modern-600m`：Peak LR `4.5e-4` → Decay 末期降至 `1e-5`
  - `modern-760m`：Peak LR `4.0e-4` → Decay 末期降至 `1e-5`
  - **Warmup**：前 2% steps 线性升温
  - **Stable（Phase A，78% steps）**：恒定 Peak LR 训练主体双语语料
  - **Decay / Annealing（Phase B，20% steps）**：余弦/1-sqrt 衰减至 `1e-5`，同时切换至高知识密度退火语料分片
  - **DDL 安全阀**：由于 Stable 阶段学习率恒定，按实际进度为末尾 20% 步数的 Phase B 和后续微调留足时间，全部训练于 12 月 7 日 08:00 前结束！
- **断点续训、轨迹快照与 Checkpoint Averaging（Model Soup）**：
  - 每 250 steps 保存 rolling `latest` 完整状态（模型/优化器/scheduler/数据游标/RNG），支持中断一键续训。
  - 每 500 步用完整英文、中文留出集计算 Loss 与 BPB，记录 JSONL 和 TensorBoard。到达 **2.5B / 5B / 7.5B / Final** tokens 时保留只读快照。
  - **Model Soup（`scripts/average_checkpoints.py`）**：在 Phase B 退火最后 20% 步数中等距保存 **5 个 checkpoints**，训练结束后做等权（或验证集 Loss 网格搜索加权）参数平均，对比单点末期权重与 Soup 权重在 Val BPB 和核心 Benchmark 上的提升，择优作为最终 `Base` 模型！

---

## 6. 三阶段后训练：通用 SFT → 具身 SFT (Full vs LoRA) → 轻量 DPO

### 6.1 Stage 1：通用中英指令微调（General Chat SFT）
- **目标**：将续写型 Base 模型转化为能准确遵循中英指令、具备清晰多轮对话能力的 Instruct 模型。
- **数据构建**（约 150k–200k 高质量中英样本，比例约 55% EN + 45% ZH，统一转为 ChatML 格式）：
  - 英文：精选 `HuggingFaceTB/smoltalk`（过滤超长 >2048 与低质样本）
  - 中文：精选高质量开源中文指令集（如 `BelleGroup/train_0.5M_CN` / `ShareGPT-CN` / `Magpie-Qwen2-Pro-ZH` 清洗去重子集）
- **训练细节**：严格 Assistant Loss Masking（Prompt token 设为 `-100`）；全参 SFT，2 epochs，LR `2e-5`（Cosine decay，warmup 5%），预计 1.5–2.5 小时。

### 6.2 Stage 2：具身智能特定任务微调 + Full-SFT vs LoRA 策略对照
紧扣《具身智能》课程主题，将“特定任务”定义为：**自然语言指令（中/英）→ 机器人高层结构化动作规划（JSON Skill Plan）**。

- **输入输出 Schema 示例**：
  - **System Prompt**：给定机器人原子技能集（`navigate_to`, `pick_up`, `place_on`, `open`, `close`, `toggle_on`, `toggle_off`, `slice`, `clean`, `hand_over`, `inspect`）与当前场景可见物体列表。
  - **User Input（中/英）**：例如 `"场景物体：[餐桌, 苹果, 水果刀, 盘子, 水槽]。请帮我把苹果洗干净切好放到餐桌的盘子里。"` 或对应英文指令。
  - **Assistant Output（严格 JSON）**：
    ```json
    {
      "goal": "Wash and slice the apple, then place it on the plate on the dining table",
      "feasible": true,
      "plan": [
        {"step": 1, "action": "pick_up", "target": "apple"},
        {"step": 2, "action": "navigate_to", "target": "sink"},
        {"step": 3, "action": "clean", "target": "apple"},
        {"step": 4, "action": "navigate_to", "target": "dining_table"},
        {"step": 5, "action": "place_on", "target": "apple", "receptacle": "plate"},
        {"step": 6, "action": "pick_up", "target": "knife"},
        {"step": 7, "action": "slice", "target": "apple"},
        {"step": 8, "action": "place_on", "target": "knife", "receptacle": "dining_table"}
      ]
    }
    ```
  - 包含约 12%–15% 的**不可行/缺物体拒答样本**（`feasible: false` + `reason`），避免模型对不存在物体盲目幻觉。
- **数据集构建与程序化状态机校验**：
  - 基于公开具身规划数据集（如 ALFRED / VirtualHome / SayCan 风格开源任务与结构化双语模板），编写确定性**具身世界状态机模拟器**（校验每一步前置条件：如容器需先 `open` 才能取物、机械手不能同时持两物、目标物体必须在场景中），构建：
    - 训练集：~18,000–25,000 条中英双语规划样本（混入 ~20% Stage 1 通用对话回放数据以防遗忘）
    - 验证集：500 条
    - **留出测试集**：**500 条**（250 英文 + 250 中文，未见场景组合 + 不可行指令）
- **微调策略对照实验（任务 4 拿高分关键）**：
  - 原生手写 `LoRALinear`（`src/model/lora.py`，不依赖 `peft` 黑盒，注入 Q/K/V/O + Gate/Up/Down，`r=16, alpha=32, dropout=0.05`，支持无损 `merge_and_unload()`）。
  - 从同一个 Stage 1 模型出发，在完全相同的 Stage 2 具身数据上分别跑：
    1. **Full-Parameter SFT**（LR `1e-5`）
    2. **LoRA SFT**（LR `1e-4`，可训练参数占比 ~1.5%–2.5%）
  - 完整对比可训练参数占比、峰值显存、训练耗时、具身 500 题测试集指标及核心 Benchmark 遗忘幅度。

### 6.3 Stage 3：具身规划轻量 DPO 对齐（仅需 ~1–2 小时，锦上添花）
- **原理与构造（全自动零人工标注）**：
  - 使用 Stage 2 最优 SFT 模型在独立的 4,000 条指令池上按题以 `temperature=0.8` 采样 4 条候选。首轮不足 2,000 对时，对全部答对的题目以 `temperature=1.0` 补采。
  - 通过上述**确定性状态机模拟器**自动判分，筛选出真实 `(prompt, chosen=状态机验证通过的标准合法规划, rejected=模型采样出的 JSON 破损/违反物理前置条件/幻觉物体规划)` 偏好对（验收范围为 500–4,000 对）；
  - 使用原生手写 **DPO Loss**（`src/training/trainer_dpo.py`，`beta=0.1`，LR `5e-6`，1 epoch，全参更新并缓存 reference logprobs）完成偏好优化。
- **收益**：进一步显著提升 JSON 合法率、物理前置条件通过率与不可行任务拒答准确率，同时让项目工程完整覆盖 **Pretrain → SFT → LoRA 对比 → DPO** 现代 LLM 全流程。

---

## 7. 核心能力 Benchmark 评测体系（汇报核心）

本评测体系严格遵循**“聚焦模型核心能力、剔除边缘/高噪声基准、全程权威工具标准化复现”**原则。

### 7.1 明确剔除的边缘/低信噪比 Benchmark
针对 0.6B–0.76B 从零训练双语模型，**不引入**：
- `GSM8K / MATH / HumanEval / MBPP / GPQA / BBH`：属高阶涌现/代码数学专精能力，非通用基座核心短板评测，该算力下信噪比偏低。
- `TruthfulQA / RealToxicityPrompts / Needle-in-a-Haystack`：属安全对齐或超长上下文边缘能力。

### 7.2 选定的核心能力 Benchmark 矩阵（4 大核心维度）

全部通过 `lm-evaluation-harness` 对接自定义 HF Wrapper（`src/eval/hf_wrapper.py`）统一跑出，确保评测口径与业界一致：

| 核心能力维度 | Benchmark | 语言 | 评测设定 | 主汇报指标 | 选型意义 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **1. 语言建模基础** | `Val Set (EN / ZH)` | EN + ZH | 留出验证集 | **BPB (Bits-Per-Byte)** & PPL | 跨词表公平衡量最底层的下一词预测能力 |
| **1. 语言建模基础** | `WikiText-2` | EN | 0-shot | Word PPL / BPB | 经典语言模型标准困惑度基准 |
| **1. 语言建模基础** | `LAMBADA (OpenAI)` | EN | 0-shot | `acc` & `ppl` | 长程上下文精准预测最末关键词能力 |
| **2. 常识与物理推理** | `HellaSwag` | EN | 0-shot | `acc_norm` (随机 25%) | 最权威的日常常识补全基准，区分度极平滑 |
| **2. 常识与物理推理** | `PIQA` | EN | 0-shot | `acc_norm` (随机 50%) | **物理交互常识推理**，与具身智能天然契合 |
| **2. 常识与物理推理** | `WinoGrande` | EN | 0-shot | `acc` (随机 50%) | 语境指代消解与逻辑常识 |
| **3. 中英世界知识** | `ARC-Easy` | EN | 0-shot | `acc_norm` (随机 25%) | 基础科学知识问答，FineWeb-Edu 上区分度极高 |
| **3. 中英世界知识** | `ARC-Challenge` | EN | 0-shot | `acc_norm` (随机 25%) | 进阶科学推理与知识综合 |
| **3. 中英世界知识** | `MMLU` | EN | 5-shot | `acc` (随机 25%) | 英文综合学科核心知识基准 |
| **3. 中英世界知识** | `C-Eval` | ZH | 5-shot | `acc` (随机 25%) | 中文综合学科核心知识基准 |
| **3. 中英世界知识** | `CMMLU` | ZH | 5-shot | `acc` (随机 25%) | 中文多领域核心知识基准（与 MMLU 对称） |
| **4. 特定下游任务（具身规划）** | `Embodied-Plan-Test (500)` | EN + ZH | 0-shot (Chat) | **JSON 合法率 / 状态机可执行率 / Step F1 / 不可行拒答 Acc** | 量化展示 Base → Full-SFT / LoRA → DPO 演进 |

### 7.3 横向对比基线与纵向演化追踪
1. **横向公开基线对照**：在 `outputs/FINAL_METRICS_REPORT.md` 中使用同口径 `lm-eval` 对比：
   - 同参数/经典基线：`GPT-2 Medium (355M)`、`Pythia-410M`、`SmolLM-360M`、`GPT-2 Large (774M)`
   - 工业万亿级 Token 参考上界：`Qwen2.5-0.5B`（注明其训练 Token 量为 18T，作为工业界参考标尺）
2. **纵向训练轨迹**：对 `2.5B / 5B / 7.5B / Final / Final-Soup` checkpoints 跑核心基准子集（BPB + HellaSwag + PIQA + ARC-E + MMLU + C-Eval），生成能力涌现曲线。
3. **后训练演化对比**：完整对比 `Base (Soup) → Stage 1 Chat-SFT → Stage 2 Embodied (Full-SFT) → Stage 2 Embodied (LoRA) → Stage 3 Embodied (DPO)`。

---

## 8. 监控、可视化与推理部署

### 8.1 本地实验监控（零外部账号依赖）
- **TensorBoard**：写入 `outputs/tb/<run_name>/`，记录 `train/loss`, `val/en_loss`, `val/zh_loss`, `val/en_bpb`, `val/zh_bpb`, `lr`, `grad_norm`, `throughput_tok_s`, `gpu_mem_gb`。
- **结构化日志**：同步追加写入 `outputs/logs/<run_name>.jsonl`。
- **自动出图脚本**（`scripts/plot_curves.py`）：一键生成高清 PNG 图表到 `report/figures/`：
  1. `ablation_gpt2_vs_modern.png`（经典 GPT-2 vs 现代 GPT Loss/BPB 对比）
  2. `pretrain_loss_and_bpb.png`（主模型中英文预训练 Loss/BPB 曲线，标出 WSD 退火起点）
  3. `benchmark_trajectory.png`（核心 Benchmark 随 Token 数增长与 Model Soup 收益曲线）
  4. `posttrain_comparison.png`（Base / Full-SFT / LoRA / DPO 在具身规划与通用保持度上的对比）

### 8.2 推理与部署展示
- **`src/inference/generate.py`**：支持 KV-Cache、`temperature`、`top_p`、`top_k`、`repetition_penalty`、流式输出（Generator）与推理速度测速（tokens/s）。
- **`src/inference/chat_cli.py`**：终端交互式对话程序，支持切换 Base 续写 / 通用对话 / 具身任务规划三种模式。
- **`src/inference/web_demo.py`**：轻量 **Gradio Web 界面**，支持实时流式生成、采样参数调节、模型权重切换（Base / Chat SFT / Embodied Full-SFT / LoRA / DPO）及具身规划 JSON 实时状态机合法性校验展示。

---

## 9. 推荐代码目录结构（Codex 实现蓝图）

```text
hw3-llm-from-scratch/
├── PLAN.md                         # 本工程规格书
├── README.md                       # 开源主页：架构亮点、参数表、Benchmark 总表、复现指南、数据集来源链接
├── LICENSE                         # MIT License
├── .gitignore                      # 忽略大文件、数据、权重、TB 日志
├── requirements.txt                # Python 依赖清单
├── environment.yml                 # Conda 环境导出文件
├── configs/
│   ├── datasets.yaml               # 公开数据源 URL、两阶段配比与采样配置
│   ├── tokenizer.yaml              # 49152 双语 Byte-level BPE 配置
│   ├── model_ablation_gpt2.yaml    # 123M 经典 GPT-2 对照配置
│   ├── model_ablation_modern.yaml  # 123M 现代 GPT 对照配置
│   ├── model_main_411m.yaml        # 411M BF16 对照配置
│   ├── model_main_600m.yaml        # 594M 现代 GPT 探针候选配置
│   ├── model_main_760m.yaml        # 758M 历史校准配置
│   ├── pretrain_main.yaml          # 主预训练 WSD 两阶段超参配置（经吞吐校准后锁定）
│   ├── sft_general.yaml            # Stage 1 通用双语 SFT 配置
│   ├── sft_embodied.yaml           # Stage 2 具身规划全参 / LoRA 配置
│   └── dpo_embodied.yaml           # Stage 3 具身规划轻量 DPO 配置
├── src/
│   ├── __init__.py
│   ├── tokenizer/
│   │   ├── train_tokenizer.py      # 从零训练 48k 中英 Byte-level BPE
│   │   └── inspect_tokenizer.py    # 词表与中英压缩率对比报告
│   ├── data/
│   │   ├── download_pretrain.py    # 流式下载 Phase A / Phase B EN+ZH 公开语料并记录来源
│   │   ├── prepare_shards.py       # 多进程分词打包为 uint16 memmap 分片 + 留出验证集
│   │   ├── pretrain_dataset.py     # 零拷贝 memmap 两阶段课程预训练 Dataset
│   │   ├── prepare_sft.py          # 清洗构建 Stage 1 通用中英 ChatML 数据
│   │   ├── embodied_sim.py         # 确定性具身世界状态机模拟器（前置条件 & 合法性检验）
│   │   ├── prepare_embodied.py     # 构建带状态机验证的 Stage 2 具身规划数据与 500 题测试集
│   │   ├── prepare_dpo.py          # 采样并经状态机自动筛选 Stage 3 DPO 偏好对
│   │   └── sft_dataset.py          # 支持严格 Assistant Loss Masking 的 SFT/DPO Dataset
│   ├── model/
│   │   ├── config.py               # GPTConfig（支持 classic_gpt2 / modern_gpt 切换）
│   │   ├── layers.py               # RMSNorm, RoPE, QK-Norm, GQA/MHA + KVCache, SwiGLU/GELU
│   │   ├── gpt.py                  # GPTForCausalLM 主模型、权重初始化、前向与参数统计
│   │   └── lora.py                 # 原生手写 LoRALinear 注入、冻结、保存与 merge_and_unload
│   ├── training/
│   │   ├── trainer_pretrain.py     # BF16(可选FP8) + torch.compile + WSD 两阶段课程 + 断点续训
│   │   ├── trainer_sft.py          # 支持 Full-SFT 与 LoRA 的统一微调训练器
│   │   ├── trainer_dpo.py          # 原生手写 DPO 偏好对齐训练器
│   │   └── utils.py                # 随机种子、梯度范数、WSD 调度、checkpoint 管理
│   ├── eval/
│   │   ├── hf_wrapper.py           # 将自研 GPT 封装为标准 HF PreTrainedModel（对接 lm-eval）
│   │   ├── run_benchmarks.py       # 一键运行全部核心 Benchmark（lm-eval + BPB）并汇总表格
│   │   └── eval_embodied.py        # 具身规划 500 题测试集自动评测（JSON/状态机可执行率/F1）
│   └── inference/
│       ├── generate.py             # KV-Cache 流式采样引擎 + 推理吞吐测速
│       ├── chat_cli.py             # CLI 交互演示（Base / Chat / Embodied 模式）
│       └── web_demo.py             # 轻量 Gradio Web 演示界面（含状态机实时校验）
├── scripts/
│   ├── count_params.py             # 精确参数量与模块占比统计
│   ├── benchmark_throughput.py     # Phase 2 五分钟 RTX 6000D 吞吐与 FP8 校准脚本
│   ├── average_checkpoints.py      # Phase 4 退火末期 Checkpoint Averaging (Model Soup)
│   ├── plot_curves.py              # 自动读取 JSONL/JSON 生成报告配图 PNG
│   └── generate_final_report.py    # 汇总生成 outputs/FINAL_METRICS_REPORT.md
├── tests/                          # 单元测试（前向/反向、KV-Cache 一致性、LoRA merge、DPO loss、Loss Masking、状态机校验）
├── data/                           # （Git 忽略）原始与预处理数据分片
├── checkpoints/                    # （Git 忽略）分词器、预训练与微调权重
├── outputs/                        # 日志、Benchmark 汇总表、FINAL_METRICS_REPORT.md
└── report/figures/                 # 自动生成的实验曲线 PNG
```

---

## 10. 训练排期与验收门槛

按主预训练 155 小时、后训练 14–16 小时倒排，主预训练最晚应于 11 月 30 日 05:00（预留 16 小时）至 07:00（预留 14 小时）启动，均为北京时间。探针、备料和消融占用这之前的时间。若开跑更晚，先按 12 月 7 日 08:00 截止时间核算可用墙钟与实际可训 tokens，再由用户确认；探针对照表统一使用 139.5 小时作基准。

| 阶段 | 日期窗口 | 核心任务 | 强制验收标准（Gate） |
| :--- | :---: | :--- | :--- |
| **Phase 0：基础设施** | 11/29 晚 – 11/30 早 | 初始化独立 Git 仓库（MIT + `.gitignore`）；创建 `llm-scratch` Conda 环境并验证 RTX 6000D Blackwell BF16 + SDPA | GPU BF16 冒烟通过；`pytest` 正常；首次规范 commit 完成 |
| **Phase 1：分词与数据管线** | 11/30 上午 – 下午 | 流式下载 Phase A/B 双语语料；从零训练 49152 BPE 分词器；多进程打包 `uint16` memmap 分片（2B Pilot 验收；定档后补齐）与留出 EN/ZH 验证集 | 无 `<unk>`、中文压缩率较 GPT-2 显著提升；验证集零重叠；I/O 不拖慢 GPU |
| **Phase 2：模型、单测与三档吞吐探针** | 停服获批后 | 实现 `GPTForCausalLM`、`KVCache`、`LoRA`、`hf_wrapper`、`embodied_sim` 与全部单测；**获批后停止 vLLM，跑三档吞吐及条件式稳定性对照** | `pytest` 100% 通过（KV-Cache 误差 `<1e-4`、LoRA merge 误差 `<1e-5`）；`lm-eval` 冒烟跑通；**按 594M 精度判据定档并汇报** |
| **Phase 3：架构消融对照** | 本次连续授权（两组合计 ≤3h） | 每组相同 0.35B tokens 下训练 `classic_gpt2-123m` vs `modern_gpt-123m` 并评测 | 现代架构同算力下 Val BPB 与核心 Benchmark 明显胜出；生成 `ablation_gpt2_vs_modern.png` |
| **Phase 4：主模型全量预训练 + Model Soup** | 消融、测试及全部备料通过后（155h 墙钟预算） | 启动唯一主模型 WSD 两阶段预训练（80% Stable + 20% 高密度退火）；留存 2.5B/5B/7.5B/Final 快照；末期 5 个 checkpoint 做 Model Soup | 全程无 NaN/Loss Spike；退火与 Model Soup 进一步压低 Val BPB 并拉升核心基准 |
| **Phase 5：三阶段后训练（Chat SFT + Embodied Full/LoRA + 轻量 DPO）** | 主预训练后（~14–16h，12/07 08:00 前结束） | Stage 1 通用双语 SFT；构建 500 题具身测试集；同数据跑 Stage 2 Full-SFT vs LoRA 对比；自动筛选偏好对跑 Stage 3 轻量 DPO | 具身 JSON 合法率与状态机可执行率实现跨越式提升；Full-SFT vs LoRA vs DPO 对比数据齐全 |
| **Phase 6：全量核心 Benchmark 与汇报汇总** | 训练结束后（~8h） | 跑齐全套 4 维核心 Benchmark（含公开基线、训练轨迹与后训练各阶段）；运行绘图与汇报生成脚本 | 产出 `outputs/FINAL_METRICS_REPORT.md`、`outputs/benchmark_summary.json` 及全部 `report/figures/*.png` |
| **Phase 7：部署验收、恢复 vLLM 与开源收尾** | 12/07 全天（缓冲日） | 验收 CLI 与 Gradio Web UI；撰写双语开源 `README.md`；收到用户通知后恢复 3 个 vLLM 容器；完成作业报告与提交 | Demo 流畅；仓库干净无大文件；按用户通知确认 vLLM 服务状态；按时高质量提交 |

---

## 11. 最终工程汇报交付标准（`outputs/FINAL_METRICS_REPORT.md`）

Codex 完成所有实验后，必须自动汇总生成 `outputs/FINAL_METRICS_REPORT.md`（同步保留结构化 `outputs/benchmark_summary.json`），核心包含以下 5 张硬核汇总表：

1. **模型参数量与训练规格明细表**：最终选定的 594M 精度、总参数量、非嵌入参数量、各组件（Embedding / Attention / MLP / Norm）参数占比、上下文长度、词表大小与中英压缩率、实际训练总 Tokens、$D / N_{\text{non-emb}}$、实测吞吐（tok/s）、精度（BF16/FP8）与总耗时。
2. **架构消融对照表（每组 0.35B tokens）**：`Classic GPT-2 (~123M)` vs `Modern GPT (~123M)` 的 EN/ZH BPB、吞吐与核心 Benchmark 对比。
3. **预训练核心能力 Benchmark 总表（含公开基线与 Model Soup 增益）**：
   - 列：`EN BPB | ZH BPB | WikiText-2 | LAMBADA | HellaSwag | PIQA | WinoGrande | ARC-E | ARC-C | MMLU (5-shot) | C-Eval (5-shot) | CMMLU (5-shot)`
   - 行：公开基线（`GPT-2 Medium 355M`, `Pythia-410M`, `SmolLM-360M`, `GPT-2 Large 774M`, `Qwen2.5-0.5B [工业上界参考]`）+ 本项目中间轨迹（`2.5B / 5B / 7.5B`）+ 本项目 `Final Base` + `Final Base (Model Soup)`。
4. **后训练演进与策略对照表**：`Base (Soup)` vs `Stage 1 Chat-SFT` vs `Stage 2 Embodied Full-SFT` vs `Stage 2 Embodied LoRA` vs `Stage 3 Embodied DPO` 的可训练参数、显存、耗时、具身 500 题四项指标（JSON 合法率 / 状态机可执行率 / Step F1 / 不可行拒答 Acc），以及微调后核心 Benchmark 平均分变化（验证遗忘控制）。
5. **推理性能与定性样例展示**：BF16 + KV-Cache 下的单卡生成速度（tokens/s）与显存占用，外加中英通用问答与具身任务规划（含不可行拒答）典型输出样例。
