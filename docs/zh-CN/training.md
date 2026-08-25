# 完整训练流程

论文方法包含三个对齐阶段，并且在 Stage 2 前需要训练视觉定位模型。所有命令均读取
仓库外的特征分片，并将权重写入显式指定的输出目录。

## Stage 1A：全局对齐

使用对称的 CLIP 风格对比损失训练图像侧和文本侧映射网络：

```bash
python scripts/train/train_global_alignment.py \
  --data /path/to/features/train-00.pt /path/to/features/train-01.pt \
  --output-dir /path/to/checkpoints/global-alignment \
  --epochs 7 --batch-size 256 --device cuda:0
```

默认输入和输出维度为 768，隐藏层维度为 1024，学习率为 `8e-4`，温度为 `0.07`。
可通过 `--image-checkpoint` 和 `--text-checkpoint` 加载已有组件权重。

## Stage 1B：句法感知对齐

从 Stage 1A 初始化两个映射网络，使用图注意力聚合依赖句法节点，并训练双向细粒度
图文注意力：

```bash
python scripts/train/train_syntax_alignment.py \
  --data /path/to/features/train-00.pt /path/to/features/train-01.pt \
  --image-checkpoint /path/to/checkpoints/global-alignment/image_encoder.pt \
  --text-checkpoint /path/to/checkpoints/global-alignment/text_encoder.pt \
  --output-dir /path/to/checkpoints/syntax-alignment \
  --epochs 1 --batch-size 128 --device cuda:0
```

每个样本至少需要一个有效目标特征。本阶段除图像和文本编码器外，还会保存
`graph_attention.pt`。

## 视觉定位

构建视觉增强句法节点前，先训练 RCCF：

```bash
python scripts/train/train_visual_grounding.py \
  --data /path/to/features/refcoco-grounding.pt \
  --output-dir /path/to/checkpoints/visual-grounding \
  --epochs 150 --batch-size 256 --device cuda:0
```

损失为二元交叉熵与 `0.5` 倍 Dice 损失之和。输出包括
`visual_grounding.pt`、`best_visual_grounding.pt` 和 `training_state.pt`。

可使用以下命令检查视觉定位结果：

```bash
python scripts/inference/localize_expression.py \
  --image /path/to/example.jpg \
  --expression "person on the left" \
  --grounding-checkpoint /path/to/best_visual_grounding.pt \
  --mask-output /path/to/results/mask.png \
  --masked-image-output /path/to/results/localized.png \
  --text-encoder clip --model-name ViT-L/14 --device cuda:0
```

## Stage 2：视觉增强句法对齐

将选定单词节点替换为视觉定位得到的局部图像特征后继续训练：

```bash
python scripts/train/train_grounded_alignment.py \
  --base-data /path/to/features/train-00.pt \
  --replacement-data /path/to/features/grounded-00.pt \
  --image-checkpoint /path/to/checkpoints/syntax-alignment/image_encoder.pt \
  --text-checkpoint /path/to/checkpoints/syntax-alignment/text_encoder.pt \
  --graph-checkpoint /path/to/checkpoints/syntax-alignment/graph_attention.pt \
  --output-dir /path/to/checkpoints/grounded-alignment \
  --require-replacement --device cuda:0
```

基础记录与替换记录通过 `(image_id, caption)` 匹配。输出的 `alignment_model.pt`
包含跨模态层，是 Stage 3 推荐使用的初始化权重。

## Stage 3：困难负样本微调

Stage 3 不改变 Stage 2 模型结构，只调整训练目标：

```text
L = L_global + L_fine + 0.5 * L_hard-fine + 0.5 * L_margin
```

```bash
python scripts/train/train_hard_negative_alignment.py \
  --data /path/to/features/train-00.pt \
  --replacement-data /path/to/features/grounded-00.pt \
  --image-checkpoint /path/to/checkpoints/grounded-alignment/image_encoder.pt \
  --text-checkpoint /path/to/checkpoints/grounded-alignment/text_encoder.pt \
  --graph-checkpoint /path/to/checkpoints/grounded-alignment/graph_attention.pt \
  --alignment-checkpoint /path/to/checkpoints/grounded-alignment/alignment_model.pt \
  --output-dir /path/to/checkpoints/hard-negative-alignment \
  --hard-negative-topk 3 --device cuda:0
```

当最后一个 batch 较小时，困难负样本数量会自动限制在有效范围内。

## 权重与最终发布

训练目录可能包含：

- `image_encoder.pt`：图像投影映射网络；
- `text_encoder.pt`：文本投影映射网络；
- `graph_attention.pt`：依赖图注意力模块；
- `alignment_model.pt`：完整的句法与跨模态对齐模型；
- `training_state.pt`：优化器、调度器、轮次和模型状态。

论文最终用于特征投影的是图像和文本两个编码器。发布时建议将历史文件重命名为：

```text
mappingI/stage3-better.pt -> image_encoder.pt
mappingT/stage3-better.pt -> text_encoder.pt
```

模型权重可能超过 GitHub 普通文件限制，建议使用 GitHub Release 附件或 Git LFS，并
提供文件校验值。仅评估最终模型的用户不需要下载中间阶段权重。

## 可复现运行建议

- 保存完整命令行参数和依赖版本；
- 不同骨干模型的特征分片与权重应分目录保存；
- 设置 `--seed`，需要断点续训时保留 `training_state.pt`；
- 完整训练前先使用小分片验证环境和数据格式。
