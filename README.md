# Embodied-GPT

从零训练的中英双语自回归模型。项目使用 Python 3.11 和支持 SM120 的 CUDA PyTorch。

```bash
conda env create -f environment.yml
conda run -n llm-scratch bash scripts/conda/install-hooks.sh
conda activate llm-scratch
python -m pytest -q
```

工程规格见 [PLAN.md](PLAN.md)。本次消融和主预训练共用已授权的单卡窗口。

## 双语语料

数据源为 [FineWeb-Edu sample-100BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[Cosmopedia-v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)、[OpenCSG 中文教育语料](https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2) 和 [Wikipedia 20231101.en / zh](https://huggingface.co/datasets/wikimedia/wikipedia)。采样配比与快照见 [configs/datasets.yaml](configs/datasets.yaml)。A 使用 FineWeb 教育分数至少 3 的文本。B 使用分数至少 4 的文本、Cosmopedia 教材和首批 16,384 条 OpenCSG 样本确定的 P80 阈值。

```bash
python -m src.data.prepare_shards --a-tokens 2000000000
python -m src.tokenizer.inspect_tokenizer
```

程序按完整文档写入分片，在 manifest 中记录实际 token 数和 UTF-8 字节数。每处理完一个源 Parquet 就原子更新该阶段的 manifest，并记录每个来源的下一文件序号。重跑会从首个未提交的源文件继续。训练数据、指纹缓存和模型文件保存在本地。

扩量时，程序分批读取 Parquet，在内存中用 Rust tokenizer 并行编码，直接写出 A/B 各自的 `uint16` 文件。Phase A 只检查评分、保留标记与固定验证文本的精确匹配。Phase B 额外筛除评测题目指纹。每个新增源文件在校验 LFS 摘要后读取，提交其分片后释放临时下载。分片按字节长度验收，manifest 绑定分词器签名。可用 `PRETRAIN_PARQUET_MIRROR=modelscope` 优先从 ModelScope 续传；两个镜像均按同一固定版本的 LFS SHA256 验收。

2026-11-29 的 Pilot 使用提交 `d1a5a84` 的取样与过滤方式。压缩率和真实数据量见 [分词器报告](outputs/tokenizer_metrics.json) 和 [Pilot 报告](outputs/pilot_report.json)。

## 模型与评测

`configs/model_*.yaml` 定义 411M、594M、758M 三档主模型和两种约 123M 参数的对照架构。可在 CPU 上统计参数并复现随机小模型的 ARC-Easy 集成测试。

```bash
python -m scripts.count_params --output outputs/model_parameters.json
python -m src.eval.run_benchmarks checkpoints/phase2-smoke --create-smoke
python -m src.eval.run_benchmarks checkpoints/phase2-smoke --device cpu --tasks arc_easy --limit 4 --output outputs/lm_eval_smoke.json
```

实际训练检查点可通过 `python -m src.eval.run_benchmarks checkpoints/base-hf --export-from checkpoints/pretrain/latest.pt` 导出，再交给同一评测入口。参数明细和四题冒烟结果分别见 [参数统计](outputs/model_parameters.json) 和 [lm-eval 结果](outputs/lm_eval_smoke.json)。

本轮探针须先取得停服确认。三组共用 2048 上下文、524,288 tokens/步和同一段 A 数据。eager 按 75 GB 上限筛选整除 256 的最大 micro-batch；离散档位可能低于 65 GB。仅对选中的静态形状编译骨干，词表投影使用 Liger fused linear cross-entropy。每档预热后计时 150 秒，到完整步边界结束。

```bash
conda activate llm-scratch
python -m scripts.compare_precision
```

结果写入 `outputs/optimized_probe.json`。MFU 的参考峰值为 BF16 148 TFLOPS、FP8 296 TFLOPS；FP8 模式只转换 Transformer 块的线性层。594M FP8 提速超过 1.2× 后，运行 `python -m scripts.compare_precision --stability-only` 复用该轮吞吐，同初始化、同批次各训练 200 步，每步 4 × 2048 tokens。判据为全程 loss 和梯度范数有限、末 20 步平均 loss 之差的绝对值 ≤0.03、全程裁剪前峰值梯度范数之比 FP8/BF16 ≤2。[HPE QuickSpecs](https://www.hpe.com/psnow/doc/c04123180)

主预训练按 155 小时墙钟、139.5 小时净训练预算计算。主模型为 594M，稳定性对照通过时采用 FP8，否则采用 BF16。训练目标按对应实测吞吐计算，每个阶段按实际步数切换点额外准备 5% 数据。两组 123M 消融各用 0.35B tokens，总计 ≤3 小时。本次已获消融和主预训练的连续执行授权。所有训练于北京时间 2026-12-07 08:00 前结束，vLLM 在收到用户恢复通知后启动。

2026-11-30 定档为 **594M FP8**，吞吐 20,139 tokens/s，较同档 BF16 提速 1.2134×。末 20 步平均 loss 绝对差 0.01870，峰值梯度范数比 1.2461。主训练目标为 10,113,864,045 tokens，A/B 分片累计目标分别为 8,495,353,037 和 2,124,204,211 tokens。原始三档探针保留当时 1.3× 门槛的判定。新门槛的结论和两条完整轨迹见 [200 步稳定性对照](outputs/594m_stability.json)，训练预算见 [主配置](configs/pretrain_main.yaml)。

此前的 [BF16 校准](outputs/throughput.json)、[FP8 限时记录](outputs/compare_fp8.json) 和 [411M 报告](outputs/compare_411m.json) 保存了优化前的测量。

## Phase 3 与 Phase 4

`python -m scripts.run_ablation` 在固定的 Pilot 数据顺序上分别训练两种架构，各 350,000,000 tokens。逐次验证记录保存在 `outputs/ablation.json`，曲线写入 `report/figures/ablation_gpt2_vs_modern.png`。消融使用固定的小验证样本，主训练每 500 步评估完整 EN/ZH 留出集。

`python -m src.training.trainer_pretrain` 读取锁定的主配置。每步指标写入 `outputs/logs/pretrain_main.jsonl` 和 `outputs/tb/pretrain/`。每 250 步更新 `checkpoints/pretrain/latest.pt`，从该文件续训时加 `--resume`。同目录的 `snapshots/` 保留 2.5B、5B、7.5B 和最终权重，以及 Phase B 最后五分之一内等距的五个权重快照。

本轮控制进程检查消融、补片、回归及冒烟结果，在 A/B 均达到配置的备料量且训练器通过 `check_budget` 后启动 `hw3-pretrain`。每五个连续完整稳态步按实际耗时计算吞吐，低于 16,000 tokens/s 即停机。前 20 步的实测进度或熔断原因写入 `outputs/overnight_progress.md`。
