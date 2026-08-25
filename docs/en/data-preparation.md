# Data Preparation

The training pipeline consumes offline feature shards. Raw images and model
checkpoints remain outside the repository.

## 1. Crop Detected Objects

Run Faster R-CNN, filter low-confidence or very small detections, and save each
object crop under its source image identifier:

```bash
python scripts/data/crop_object_regions.py \
  --image-dir /path/to/images \
  --output-dir /path/to/object-crops \
  --checkpoint /path/to/fasterrcnn_resnet50_fpn.pth \
  --id-strategy coco
```

Omit `--checkpoint` to use torchvision pretrained weights. Use `coco` for names
such as `COCO_train2014_000000123456.jpg`; use `stem` for Flickr30k, CC3M, and
Visual Genome style file names.

## 2. Build Alignment Features

Annotation JSON format:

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

For SmartCLIP or LongCLIP, additionally supply `--external-source` and
`--checkpoint`. Use `--start` and `--end` to create manageable shards.

Each saved sample contains:

| Field | Content |
| --- | --- |
| `image_feature` | Global image embedding |
| `obj_feature` | Detected-object embeddings |
| `caption_embed` | Full-caption embedding |
| `secondary_node` | Dependency-graph adjacency data |
| `embs_set` | Word-node and relation-node embeddings |
| `terminal_node` | Dependency root node identifiers |
| `image_id`, `caption` | Source metadata |

## 3. Prepare Visual Grounding Data

The grounding annotation pickle contains records with an image ID, an
`[x, y, width, height]` box, and a tokenized referring expression:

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

Use a text encoder compatible with the later Stage 2 feature space.

## 4. Build Grounded Syntax Features

After training the visual grounding model, replace selected dependency nodes
with localized visual embeddings:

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

Run `--help` before a full job to confirm backend-specific options. Replacement
records are later joined to base samples by `(image_id, caption)`, not by list
position.

## Storage Guidance

Generated `.pt` files can be large. Keep them in an external feature directory,
preserve shard boundaries, and record the annotation file, encoder checkpoint,
and index range used to build each shard.
