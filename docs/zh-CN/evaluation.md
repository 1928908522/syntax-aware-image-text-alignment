# 评估与结果复现

评估流程使用提前保存的特征分片，因此计算指标时不需要反复加载大型视觉语言模型。
当前整理的数据集包括 Flickr30k、Visual Genome 和 CC3M。

## 测试标注格式

```json
{
  "image.jpg": {
    "caption": ["a positive caption"],
    "caption_false": ["a perturbed caption"]
  }
}
```

生成扰动文本前可以不包含 `caption_false`。

## 对比模型特征提取

统一入口支持 CLIP、SmartCLIP、LongCLIP、BGE-VL、MetaCLIP、OpenCLIP 和 VISTA：

```bash
python scripts/evaluate/extract_baseline_features.py \
  --model clip --model-name ViT-L/14 \
  --annotations /path/to/flickr30k/build1.json \
  --image-root /path/to/flickr30k/images \
  --output /path/to/features/clip/flickr30k-build1.pt \
  --limit 1000
```

SmartCLIP、LongCLIP 和 VISTA 需要外部源码及权重参数；MetaCLIP 和 OpenCLIP
使用 `open_clip`；BGE-VL 可使用模型名称或本地目录。具体参数使用 `--help` 查看。
默认对保存的特征进行 L2 归一化。

## 扰动数据与本文方法特征

使用本地 Ollama 模型生成一种扰动：

```bash
python scripts/evaluate/prepare_evaluation_data.py generate \
  --annotations /path/to/source.json \
  --perturbation build1 \
  --model qwen2.5:7b-instruct-q4_K_M \
  --output /path/to/generated/build1.jsonl \
  --limit 1000
```

支持 `build1`、`build2`、`build3`、`build4` 和 `neutral`。JSONL 生成过程支持
断点续写。将生成文本组装为测试标注：

```bash
python scripts/evaluate/prepare_evaluation_data.py assemble \
  --annotations /path/to/source.json \
  --generations /path/to/generated/build1.jsonl \
  --output /path/to/generated/build1.json \
  --limit 1000
```

将最终图像和文本映射网络应用到冻结骨干特征：

```bash
python scripts/evaluate/prepare_evaluation_data.py extract-method \
  --base-model clip --model-name ViT-L/14 \
  --annotations /path/to/generated/build1.json \
  --image-root /path/to/images \
  --image-checkpoint /path/to/image_encoder.pt \
  --text-checkpoint /path/to/text_encoder.pt \
  --output /path/to/features/method-build1.pt --limit 1000
```

合并不同扰动类型的特征：

```bash
python scripts/evaluate/prepare_evaluation_data.py merge \
  --feature build1=/path/to/features/build1.pt \
  --feature build2=/path/to/features/build2.pt \
  --feature build3=/path/to/features/build3.pt \
  --feature build4=/path/to/features/build4.pt \
  --feature neutral=/path/to/features/neutral.pt \
  --output /path/to/features/all.pt
```

## 检索指标

```bash
python scripts/evaluate/evaluate_retrieval.py \
  --features /path/to/features/all.pt \
  --protocol both \
  --output /path/to/results/retrieval.json
```

输出包括 R@1/5/10、MRR、MedR、NDCG@1/5/10、HN-Acc 和正样本相对最困难
负样本的平均间隔。

- `standard` 的 R@K 将查询图像对应的所有描述视为正样本；其他正常指标采用逐描述
  单正样本排名；
- `perturbed` 将指定正描述与对应扰动描述、其他图像的正描述共同排序。

该实现保留论文中的指标口径，同时只对每个查询执行一次排名。

## 数据集句法相似度

```bash
python scripts/evaluate/analyze_dataset_statistics.py \
  --annotations /path/to/generated/build1.json \
  --spacy-model en_core_web_lg \
  --semantic-model /path/to/all-mpnet-base-v2 \
  --output /path/to/results/dataset-statistics.json
```

输出包括文本对数量、平均词数、依赖树编辑距离、依赖边 Jaccard 相似度、语义余弦
相似度、归一化树相似度以及综合分数：

```text
0.25 * 树相似度 + 0.25 * 依赖边 Jaccard + 0.50 * 语义相似度
```

提供 `--nli-model` 后还会统计矛盾、蕴含和中性关系比例。

## 保留的实验结果图

所有保留结果图由 `scripts/evaluate/generate_figures.py` 生成：

| 输出 | 子命令 | 含义 |
| --- | --- | --- |
| `hist.png` | `similarity-kde` | 正、负文本相似度 KDE 分布 |
| `triangle.png` | `anchor-pca` | 相对锚点的 PCA 分布 |
| `structure.png` | `structure-pca` | 聚类中心与半径 |
| `triple.png` | `triplet` | 正样本和随机负样本距离 |
| `dor2.png` | `dor` | 分布重叠率 |
| `table1.png` | `syntax-correlation` | 句法结构与干扰相关性 |

示例：

```bash
python scripts/evaluate/generate_figures.py similarity-kde \
  --baseline-features /path/to/features/smartclip-all.pt \
  --method-features /path/to/features/method-all.pt \
  --output /path/to/results/hist.png \
  --metrics-output /path/to/results/hist.json
```

支持时可使用 `--language zh --font-family SimSun` 生成中文标签。模型对比使用共同的
样本索引、PCA 空间和相似度范围，避免旧实验脚本中的采样差异。
