# 数据准备

训练流程读取预先生成的离线特征分片。原始图像、数据集和模型权重均保存在仓库外。

## 1. 裁剪检测目标

使用 Faster R-CNN 检测图像目标，过滤低置信度或面积过小的检测框，并按照原图标识
保存目标裁剪：

```bash
python scripts/data/crop_object_regions.py \
  --image-dir /path/to/images \
  --output-dir /path/to/object-crops \
  --checkpoint /path/to/fasterrcnn_resnet50_fpn.pth \
  --id-strategy coco
```

不提供 `--checkpoint` 时使用 torchvision 预训练权重。COCO 文件名使用 `coco`，
Flickr30k、CC3M 和 Visual Genome 一般使用 `stem`。

## 2. 构建对齐特征

标注 JSON 格式如下：

```json
{
  "image-id-or-filename": {
    "caption": ["first caption", "second caption"]
  }
}
```

```bash
python scripts/data/build_alignment_features.py \
  --annotations /path/to/train.json \
  --image-root /path/to/train-images \
  --image-root /path/to/validation-images \
  --output /path/to/features/train-00.pt \
  --encoder clip \
  --model-name ViT-L/14 \
  --object-id-strategy coco \
  --start 0 --end 10000
```

SmartCLIP 或 LongCLIP 还需要提供 `--external-source` 和 `--checkpoint`。
使用 `--start`、`--end` 将大规模数据划分为多个分片。

每条特征记录包括：

| 字段 | 内容 |
| --- | --- |
| `image_feature` | 全局图像特征 |
| `obj_feature` | 检测目标特征 |
| `caption_embed` | 完整描述特征 |
| `secondary_node` | 依赖句法图邻接关系 |
| `embs_set` | 单词节点和关系节点特征 |
| `terminal_node` | 依赖句法根节点标识 |
| `image_id`、`caption` | 原始元数据 |

## 3. 准备视觉定位数据

视觉定位标注 pickle 中每条记录包含图像 ID、`[x, y, width, height]` 格式的框和
分词后的指代表达：

```python
{"image_id": 123456, "box": [x, y, width, height],
 "caption": ["person", "on", "the", "left"]}
```

```bash
python scripts/data/prepare_grounding_dataset.py \
  --annotations /path/to/refcoco.pkl \
  --image-root /path/to/coco/train2014 \
  --image-root /path/to/coco/val2014 \
  --output /path/to/features/refcoco-grounding.pt \
  --text-encoder sentence-transformer \
  --model-name /path/to/all-mpnet-base-v2 \
  --device cuda:0
```

文本编码器的特征空间应与后续 Stage 2 使用的特征保持兼容。

## 4. 构建视觉增强句法特征

完成视觉定位模型训练后，将选定的依赖句法节点替换为局部图像特征：

```bash
python scripts/data/build_grounded_syntax_features.py \
  --annotations /path/to/train.json \
  --image-root /path/to/images \
  --grounding-checkpoint /path/to/best_visual_grounding.pt \
  --image-mapping-checkpoint /path/to/image_encoder.pt \
  --output /path/to/features/grounded-00.pt \
  --encoder clip --model-name ViT-L/14 \
  --device cuda:0
```

正式运行前使用 `--help` 核对不同编码器所需参数。替换数据在训练时通过
`(image_id, caption)` 与基础特征匹配，而不是依赖列表顺序。

## 存储建议

生成的 `.pt` 文件可能较大，应存放在仓库外。建议保留分片边界，并记录每个分片
使用的标注文件、编码器权重和样本索引范围。
