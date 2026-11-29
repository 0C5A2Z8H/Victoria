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

程序按完整文档写入分片，在 manifest 中记录实际 token 数和 UTF-8 字节数。重新运行可从上次完成的分片恢复。训练数据、指纹缓存和模型文件保存在本地。
