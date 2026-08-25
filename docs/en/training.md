# Training Pipeline

The paper method has three alignment stages plus a visual-grounding prerequisite.
All commands consume external feature shards and write checkpoints to an
explicit output directory.

## Stage 1A: Global Alignment

Train image-side and text-side mapping networks with a symmetric CLIP-style
contrastive loss:

```bash
python scripts/train/train_global_alignment.py \
  --data /path/to/features/train-00.pt /path/to/features/train-01.pt \
  --output-dir /path/to/checkpoints/global-alignment \
  --epochs 7 --batch-size 256 --device cuda:0
```

The default configuration uses 768-dimensional inputs and outputs, a
1024-dimensional hidden layer, learning rate `8e-4`, and temperature `0.07`.
Optional `--image-checkpoint` and `--text-checkpoint` arguments resume component
weights.

## Stage 1B: Syntax-Aware Alignment

Initialize both mappings from Stage 1A, aggregate dependency nodes with graph
attention, and train bidirectional fine-grained image-text attention:

```bash
python scripts/train/train_syntax_alignment.py \
  --data /path/to/features/train-00.pt /path/to/features/train-01.pt \
  --image-checkpoint /path/to/checkpoints/global-alignment/image_encoder.pt \
  --text-checkpoint /path/to/checkpoints/global-alignment/text_encoder.pt \
  --output-dir /path/to/checkpoints/syntax-alignment \
  --epochs 1 --batch-size 128 --device cuda:0
```

Samples require at least one detected-object feature. This stage writes
`graph_attention.pt` in addition to image and text component checkpoints.

## Visual Grounding

Train RCCF before constructing visually grounded syntax nodes:

```bash
python scripts/train/train_visual_grounding.py \
  --data /path/to/features/refcoco-grounding.pt \
  --output-dir /path/to/checkpoints/visual-grounding \
  --epochs 150 --batch-size 256 --device cuda:0
```

The objective is binary cross-entropy plus `0.5` times Dice loss. Outputs are
`visual_grounding.pt`, `best_visual_grounding.pt`, and `training_state.pt`.

Inspect a prediction with:

```bash
python scripts/inference/localize_expression.py \
  --image /path/to/example.jpg \
  --expression "person on the left" \
  --grounding-checkpoint /path/to/best_visual_grounding.pt \
  --mask-output /path/to/results/mask.png \
  --masked-image-output /path/to/results/localized.png \
  --text-encoder clip --model-name ViT-L/14 --device cuda:0
```

## Stage 2: Visually Grounded Alignment

Train the syntax-aware model with selected word-node embeddings replaced by
localized visual features:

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

Base and replacement records are joined by `(image_id, caption)`. The output
`alignment_model.pt` includes cross-modal layers and is the preferred Stage 3
initialization.

## Stage 3: Hard-Negative Fine-Tuning

Stage 3 preserves the Stage 2 architecture and changes the objective:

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

The final short batch is handled automatically when it contains fewer samples
than `--hard-negative-topk` requires.

## Checkpoints and Final Release

Training directories may contain:

- `image_encoder.pt`: image projection mapping;
- `text_encoder.pt`: text projection mapping;
- `graph_attention.pt`: dependency-graph module;
- `alignment_model.pt`: complete graph and cross-modal alignment model;
- `training_state.pt`: optimizer, scheduler, epoch, and model state.

The final inference result required by the paper is the image/text encoder pair.
Rename the historical files for release as follows:

```text
mappingI/stage3-better.pt -> image_encoder.pt
mappingT/stage3-better.pt -> text_encoder.pt
```

Because model files may exceed GitHub's regular file limit, publish them as
GitHub Release assets or through Git LFS and include checksums. Intermediate
checkpoints are not required for users who only evaluate the final model.

## Reproducible Runs

- Record all CLI arguments and package versions.
- Keep feature shards and checkpoints from different backbones separate.
- Use `--seed` and retain `training_state.pt` when exact continuation is needed.
- Validate a new setup with a small feature shard before launching a full run.
