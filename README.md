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
