# Central Path Configuration

No personal absolute path is hard-coded in the source code. Every command can
still receive ordinary absolute or relative paths directly. For reproducible
multi-stage experiments, all commands also support one shared JSON path
registry through `--path-config`.

## Create a Local Configuration

Copy the tracked template and edit only the local copy:

```bash
cp configs/paths.example.json configs/paths.local.json
```

On Windows PowerShell:

```powershell
Copy-Item configs/paths.example.json configs/paths.local.json
```

`configs/paths.local.json` is ignored by Git. Use forward slashes in Windows
JSON paths to avoid escaping backslashes:

```json
{
  "datasets": {
    "flickr30k_images": "D:/datasets/flickr30k/images",
    "flickr30k_annotations": "D:/datasets/flickr30k/annotations"
  },
  "models": {
    "semantic_encoder": "D:/models/all-mpnet-base-v2"
  },
  "artifacts": {
    "evaluation_features": "D:/experiments/saita/features",
    "results": "D:/experiments/saita/results"
  },
  "final_model": {
    "image_encoder": "D:/models/saita/image_encoder.pt",
    "text_encoder": "D:/models/saita/text_encoder.pt"
  }
}
```

Keep all keys from the example file when running the complete pipeline. Values
may be absolute paths, paths relative to the configuration file, or paths that
contain environment variables.

## Use Path Aliases

Reference a configured value with `@` followed by its dotted JSON key:

```bash
python scripts/evaluate/prepare_evaluation_data.py \
  --path-config configs/paths.local.json \
  extract-method \
  --annotations @datasets.flickr30k_annotations/build1.json \
  --image-root @datasets.flickr30k_images \
  --image-checkpoint @final_model.image_encoder \
  --text-checkpoint @final_model.text_encoder \
  --output @artifacts.evaluation_features/method-build1.pt \
  --base-model clip --model-name ViT-L/14
```

The slash after an alias appends a file or subdirectory to the configured
root. For commands with subcommands, place `--path-config` before the
subcommand, as shown above.

Training example:

```bash
python scripts/train/train_global_alignment.py \
  --path-config configs/paths.local.json \
  --data @artifacts.alignment_features/train-00.pt \
         @artifacts.alignment_features/train-01.pt \
  --output-dir @artifacts.checkpoints/global-alignment
```

Merged feature arguments are also supported:

```bash
python scripts/evaluate/prepare_evaluation_data.py \
  --path-config configs/paths.local.json \
  merge \
  --feature build1=@artifacts.evaluation_features/build1.pt \
  --feature build2=@artifacts.evaluation_features/build2.pt \
  --output @artifacts.evaluation_features/all.pt
```

## Direct Paths Remain Supported

`--path-config` is optional. Existing commands with direct paths continue to
work unchanged:

```bash
python scripts/evaluate/evaluate_retrieval.py \
  --features /path/to/features/all.pt \
  --protocol both
```

This keeps individual commands portable while providing one editable path file
for full paper reproduction.
