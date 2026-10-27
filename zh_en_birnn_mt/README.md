# 中英双向循环神经网络机器翻译基线

这是一个可复现的中英句子级机器翻译基线：使用 **BiGRU 编码器 + GRU 解码器** 的 seq2seq 模型。编码器双向读取源句，前向和后向最终状态合并后初始化解码器。项目同时支持 `zh -> en` 和 `en -> zh`，默认使用字符级中文分词、基于正则的英文词级分词。

## 1. 推荐数据集

| 数据集 | 规模/特点 | 获取方式与注意事项 |
|---|---|---|
| [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100) | English-centric，覆盖 100 种语言，约 5,500 万句对；`en-zh` 配置提供 train/dev/test | 仓库内附带的 `opus-en-zh.zip` 即该数据集的 `en-zh` 分片（train 100 万、validation 2000、test 2000 句对）。数据卡标注许可证为 unknown，使用前应同时查看 OPUS 来源数据的许可。 |
| [UN Parallel Corpus v1.0](https://www.un.org/dgacm/en/content/uncorpus) | 联合国 1990–2014 年人工翻译的六语种官方文件，提供句子对；中文/英文 bitext 可直接下载 | 官方说明为公有领域，仍需保留免责声明和引用信息。适合正式、政务领域，和 OPUS 混合前应做领域标记。 |
| [PKU 863 Chinese-English Parallel Corpus](https://www.lancaster.ac.uk/fass/projects/corpus/863parallel/default.htm) | 超过 20 万句对，约 306 万英文词、287 万中文词，覆盖政府、新闻、学术、旅游等体裁 | 页面说明在线 concordancer 已停止服务；下载/再分发前应确认当前授权和数据可用性。 |
| [OPUS Corpora](https://opus.nlpl.eu/corpora) | 可选 UNPC、TED2020、News-Commentary、OpenSubtitles、WikiMatrix/CCMatrix 等多个来源 | 规模和许可按子语料变化，建议按领域单独清洗、去重、抽样。 |

第一次运行建议先用 `--max-pairs 50000` 跑通流程，正式训练再使用完整语料。

## 2. 安装

```bash
pip install -r requirements.txt
```

GPU 版 PyTorch 请按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应 CUDA 命令。CPU 也可以运行小规模实验。

## 3. 一键准备数据

仓库里已附带 `opus-en-zh.zip`（OPUS-100 `en-zh` 的 Parquet 分片：train 100 万、validation 2000、test 2000 句对）。安装依赖后直接运行：

```bash
python prepare_data.py
```

脚本不联网，会直接读取压缩包中的 train / validation / test 分片（无需手动解压），并：

- 丢弃空句、缺字段句和单侧超过 100 token 的句子；
- 跨 split 去重，验证/测试集优先保留，避免泄漏到训练集；
- 把 validation 写成 `valid.jsonl`，词表只从 train 统计；
- 在 `data/opus100_zh_en/` 下输出 `train.jsonl`、`valid.jsonl`、`test.jsonl` 和 `vocab.json`。

数据量较大，先跑通流程可以只取 5 万训练句对：

```bash
python prepare_data.py --max-pairs 50000
```

`--max-pairs` 只限制 train，valid/test 保持完整。默认方向是 `zh -> en`；要训练反方向：

```bash
python prepare_data.py --src-lang en --tgt-lang zh   # 输出 data/opus100_en_zh
```

压缩包不在脚本同目录时用 `--archive` 指定，输出目录可用 `--output-dir` 覆盖；`--max-tokens`、`--min-freq`、`--max-vocab-size` 也可按需调整。

生成的 JSONL 与 `vocab.json` 格式和训练脚本完全兼容，输出目录即 `train.py` 的 `--data-dir`。

## 4. 训练

所有参数都有默认值，数据准备好后直接运行：

```bash
python train.py
```

默认读取 `data/opus100_zh_en`，保存到 `checkpoints/zh_en`（目录名由数据方向自动推导），训练 15 个 epoch。需要调整时再覆盖参数，例如：

```bash
python train.py --data-dir data/opus100_en_zh --epochs 30 --batch-size 128
```

训练中会打印 train/valid loss 和 token-level perplexity，并保存验证集 loss 最好的 `best.pt`。可用 `--device cuda` 或 `--device cpu` 指定设备。

## 5. 预测

```bash
python predict.py \
  --checkpoint checkpoints/zh_en/best.pt \
  --text "今天天气很好。"

python predict.py \
  --checkpoint checkpoints/zh_en/best.pt \
  --input-file examples.txt --output-file translations.txt
```

预测脚本使用贪心解码；`--max-len` 控制生成长度。研究或生产使用时，可在此基础上加入 attention、beam search、SentencePiece/BPE、BLEU/chrF 评测和领域采样。

## 6. 文件说明

- `prepare_data.py`：从本地 `opus-en-zh.zip` 读取、清洗、切分、构建词表。
- `model.py`：BiGRU 编码器、GRU 解码器和 seq2seq 前向/贪心解码。
- `train.py`：训练、验证、保存 checkpoint。
- `predict.py`：加载 checkpoint 并翻译句子或文件。
- `requirements.txt`：运行依赖。

该模型是教学和基线实现，使用词表外 `<unk>`，不等同于工业级翻译系统；在小数据或长句上会有明显的上下文和词序限制。
