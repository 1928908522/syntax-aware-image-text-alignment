# Syntax-Aware Image-Text Alignment

[中文说明](README_zh-CN.md) | English

Official implementation of a syntax-aware image-text feature alignment method.
The method learns an image projection encoder and a text projection encoder on
top of frozen vision-language features. The projected representation is
designed to better distinguish positive captions from syntactically similar
hard negatives.

## Highlights

- CLIP-style global contrastive alignment.
- Dependency-graph attention for syntax-aware text aggregation.
- Visual grounding that replaces selected syntax nodes with local image features.
- Hard-negative contrastive and margin objectives.
- Offline evaluation for CLIP, SmartCLIP, LongCLIP, BGE-VL, MetaCLIP,
  OpenCLIP, and VISTA.
- Reproducible retrieval metrics, dataset statistics, and retained figures.

## Method Pipeline

| Paper stage | Purpose | Main entry point |
| --- | --- | --- |
| Data preparation | Build global, object, caption, and syntax-graph features | `scripts/data/build_alignment_features.py` |
| Stage 1A | Train global image/text projection encoders | `scripts/train/train_global_alignment.py` |
| Stage 1B | Add dependency-graph and cross-modal attention | `scripts/train/train_syntax_alignment.py` |
| Visual grounding | Train RCCF and localize text expressions | `scripts/train/train_visual_grounding.py` |
| Stage 2 | Replace syntax nodes with local visual features | `scripts/train/train_grounded_alignment.py` |
| Stage 3 | Fine-tune with hard-negative objectives | `scripts/train/train_hard_negative_alignment.py` |
| Evaluation | Compute standard and perturbed retrieval metrics | `scripts/evaluate/evaluate_retrieval.py` |

## Quick Start

```bash
conda create -n saita python=3.10 -y
conda activate saita
pip install -e .
pip install -e ".[clip,evaluation,figures]"
python -m spacy download en_core_web_lg
```

All datasets, pretrained backbones, generated features, and checkpoints are
provided as command-line paths. They are intentionally not embedded in the
repository. For a complete reproduction, copy `configs/paths.example.json` to
`configs/paths.local.json` and edit the paths once.

## Final Encoders

The final paper model consists of two mapping-network checkpoints:

- `image_encoder.pt`: image-side projection encoder;
- `text_encoder.pt`: text-side projection encoder.

Historical files named `mappingI/stage3-better.pt` and
`mappingT/stage3-better.pt` correspond to these components respectively.

## Documentation

- [Installation and dependencies](docs/en/installation.md)
- [Central path configuration](docs/en/path-configuration.md)
- [Data preparation](docs/en/data-preparation.md)
- [Training pipeline](docs/en/training.md)
- [Evaluation and figures](docs/en/evaluation.md)
- [Repository structure and naming](docs/en/repository-structure.md)
- [Chinese documentation](docs/zh-CN/README.md)

## Verification

```bash
python -m unittest discover -s tests -v
```

The lightweight test suite does not require the research datasets. Use each
script with `--help` to inspect its complete configuration surface.

## Citation and License

Citation metadata and the project license should be added after the paper's
bibliographic information and release terms are finalized. Until a license is
provided, the source remains copyrighted by its authors.
