# Embodied-GPT

从零训练的中英双语自回归模型。项目使用 Python 3.11 和支持 SM120 的 CUDA PyTorch。

```bash
conda env create -f environment.yml
conda run -n llm-scratch bash scripts/conda/install-hooks.sh
conda activate llm-scratch
python -m pytest -q
```

工程规格见 [PLAN.md](PLAN.md)。GPU 吞吐校准、消融和主预训练分别申请独占窗口。

## 双语语料

数据源为 [FineWeb-Edu sample-100BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)、[Cosmopedia-v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)、[OpenCSG 中文教育语料](https://huggingface.co/datasets/opencsg/chinese-fineweb-edu-v2) 和 [Wikipedia 20231101.en / zh](https://huggingface.co/datasets/wikimedia/wikipedia)。采样配比与快照见 [configs/datasets.yaml](configs/datasets.yaml)。A 使用 FineWeb 教育分数至少 3 的文本。B 使用分数至少 4 的文本、Cosmopedia 教材和首批 16,384 条 OpenCSG 样本确定的 P80 阈值。

```bash
python -m src.data.prepare_shards --a-tokens 2000000000
python -m src.tokenizer.inspect_tokenizer
```

程序按完整文档写入分片，在 manifest 中记录实际 token 数和 UTF-8 字节数。每处理完一个源 Parquet 就原子更新该阶段的 manifest，并记录每个来源的下一文件序号。重跑会从首个未提交的源文件继续。训练数据、指纹缓存和模型文件保存在本地。

扩量时，程序分批读取 Parquet，在内存中用 Rust tokenizer 并行编码，直接写出 A/B 各自的 `uint16` 文件。Phase A 只检查评分、保留标记与固定验证文本的精确匹配。Phase B 额外筛除评测题目指纹。每个新增源文件在校验 LFS 摘要后读取，提交其分片后释放临时下载。分片按字节长度验收，manifest 绑定分词器签名。

2026-11-29 的 Pilot 使用提交 `d1a5a84` 的取样与过滤方式。压缩率和真实数据量见 [分词器报告](outputs/tokenizer_metrics.json) 和 [Pilot 报告](outputs/pilot_report.json)。

## 模型与评测

`configs/model_*.yaml` 定义 411M、594M、758M 三档主模型和两种约 123M 参数的对照架构。可在 CPU 上统计参数并复现随机小模型的 ARC-Easy 集成测试。

```bash
python -m scripts.count_params --output outputs/model_parameters.json
python -m src.eval.run_benchmarks checkpoints/phase2-smoke --create-smoke
python -m src.eval.run_benchmarks checkpoints/phase2-smoke --device cpu --tasks arc_easy --limit 4 --output outputs/lm_eval_smoke.json
```

实际训练检查点可通过 `python -m src.eval.run_benchmarks checkpoints/base-hf --export-from checkpoints/pretrain/latest.pt` 导出，再交给同一评测入口。参数明细和四题冒烟结果分别见 [参数统计](outputs/model_parameters.json) 和 [lm-eval 结果](outputs/lm_eval_smoke.json)。

获得独占窗口后，运行 `python -m scripts.benchmark_throughput`。两档模型均用 BF16、编译后的前反向、实际 A 分片与每步 524,288 tokens。显存调优和预热完成后各测 150 秒，采样在完整优化步边界结束，报告实际经过的秒数。MFU 使用 RTX PRO 6000D 84 GB 的 148 TFLOPS BF16 参考峰值。[HPE QuickSpecs](https://www.hpe.com/psnow/doc/c04123180)

上述命令复现第一轮 594M / 758M BF16 对比，将统计写入 `outputs/throughput.json`，并生成该轮的候选配置。第二轮已将 [主训练配置](configs/pretrain_main.yaml) 锁定为 411M BF16，实测 21,548 tokens/s，94.5 小时净预算对应 7,330,662,662 tokens。594M FP8 在十分钟限时内完成预热，未取得完整稳态步。两轮实测分别见 [第一轮 BF16 基线](outputs/throughput.json)、[FP8 限时记录](outputs/compare_fp8.json) 和 [411M BF16 报告](outputs/compare_411m.json)。其中 `prepare_tokens.A` 和 `prepare_tokens.B` 是传给分片程序的累计目标，已为各自阶段预留 5%。训练器从打乱的 A/B 独立序列读取数据，在总步数的 80% 边界切换，并在最后一步只计入剩余目标 tokens。
