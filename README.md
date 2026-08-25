# A Syntax-Aware Fine-Grained Image-Text Alignment Method for Structural Semantic Ambiguity

[中文说明](README_zh-CN.md) | English

Official implementation of our syntax-aware framework for robust image-text
retrieval. The method is designed for high-precision settings in which a model
must distinguish a correct caption from hard negatives that preserve a similar
syntactic structure while changing critical semantics.

## Motivation

We identify **Structural Semantic Ambiguity (SSA)**: existing dual-encoder
vision-language models can map syntactically similar but semantically incorrect
captions close to the matching image. Because conventional models primarily
rely on global or token-level contextual semantics, they do not explicitly
encode subject-predicate, negation, modification, and other dependency
constraints. This can blur local decision boundaries and cause retrieval
misranking even when the changed meaning is substantial.

The repository implements a pluggable pair of image and text projection
encoders on top of frozen vision-language backbones. The learned projections
inject explicit syntax into fine-grained cross-modal alignment and refine the
representation space around highly confusable negatives.

## Core Contributions

- **Problem formulation and targeted evaluation.** We quantify the relationship
  between syntactic similarity and cross-modal confusion, define SSA, and build
  structurally perturbed test subsets on Flickr30k, CC3M, and Visual Genome.
  Five perturbation families are filtered jointly by syntactic similarity and
  retrieval mismatch.
- **Structure-aware Fine-grained Alignment (SFA).** Dependency parses are
  represented as graphs and encoded with relation-aware graph attention.
  Visual grounding and bidirectional multi-granularity cross-attention then
  connect syntax nodes with local image regions.
- **Structure-aware Representation Refinement (SRR).** Top-K confusable
  negatives receive greater weight in the contrastive objective, while a
  semantic margin constraint explicitly separates positives from hard
  negatives.
- **Pluggable dual-encoder design.** The framework keeps the pretrained
  backbone frozen and can be integrated with CLIP, SmartCLIP, and LongCLIP.
  Evaluation also covers MetaCLIP, OpenCLIP, BGE-VL, and VISTA.
- **Consistent empirical gains.** Across all structurally perturbed test
  subsets, the paper reports an average improvement of 24.9 percentage points
  in both R@1 and NDCG@1, together with reduced representation overlap and
  clearer decision boundaries.

## Framework Overview

The complete method follows a progressive three-stage optimization strategy:

1. **Coarse alignment:** learn image-side and text-side projection encoders with
   standard global contrastive learning.
2. **SFA:** encode dependency structure, localize syntax-related visual regions,
   and perform bidirectional fine-grained image-text interaction.
3. **SRR:** refine the structure-enhanced embedding space using hard-negative
   weighted contrastive learning and semantic margin constraints.

The final inference artifact remains a lightweight pair of projection encoders.
Datasets, pretrained backbones, and intermediate features are external inputs
and are not bundled with the repository.

## Experimental Results

The following analyses visualize how syntax-aware alignment changes the
image-text representation space. The figures are reproducible with
`scripts/evaluate/generate_figures.py`; see the
[evaluation guide](docs/en/evaluation.md) for the corresponding commands.

<table>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/syntax_interference_correlation.png" alt="Syntax-interference correlation"><br><b>Syntax-interference correlation</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/similarity_margin_distribution.png" alt="Similarity margin distribution"><br><b>Positive-negative similarity margin</b></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/anchor_relative_pca.png" alt="Anchor-relative PCA"><br><b>Anchor-relative PCA distribution</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/structure_pca.png" alt="Representation structure PCA"><br><b>Cluster structure and radius</b></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="docs/assets/results/triplet_distance_comparison.png" alt="Triplet distance comparison"><br><b>Positive and random-negative distances</b></td>
    <td align="center" width="50%"><img src="docs/assets/results/distribution_overlap_ratio.png" alt="Distribution overlap ratio"><br><b>Distribution overlap ratio</b></td>
  </tr>
</table>

## Method Pipeline

| Paper stage | Purpose | Main entry point |
| --- | --- | --- |
| Data preparation | Build global, object-region, caption, and dependency-graph features | `scripts/data/build_alignment_features.py` |
| Stage 1A: coarse alignment | Train image/text projections with global contrastive learning | `scripts/train/train_global_alignment.py` |
| Stage 1B: SFA structure encoding | Encode dependency relations with graph attention | `scripts/train/train_syntax_alignment.py` |
| Visual grounding | Train RCCF and localize syntax-related visual regions | `scripts/train/train_visual_grounding.py` |
| Stage 2: SFA cross-modal fusion | Ground syntax nodes and perform bidirectional fine-grained alignment | `scripts/train/train_grounded_alignment.py` |
| Stage 3: SRR | Optimize confusable negatives with weighted contrastive and margin losses | `scripts/train/train_hard_negative_alignment.py` |
| Evaluation | Evaluate standard and perturbed candidate pools with retrieval/ranking metrics | `scripts/evaluate/evaluate_retrieval.py` |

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

- [`image_encoder.pt`](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/download/v0.1.0/image_encoder.pt): image-side projection encoder;
- [`text_encoder.pt`](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/download/v0.1.0/text_encoder.pt): text-side projection encoder.

Historical files named `mappingI/stage3-better.pt` and
`mappingT/stage3-better.pt` correspond to these components respectively.

Download both checkpoints from the
[v0.1.0 pretrained-model release](https://github.com/1928908522/syntax-aware-image-text-alignment/releases/tag/v0.1.0).
The release also contains `model_config.json` and `SHA256SUMS.txt`. Both
encoders use `MappingNetwork` with 768 input/output dimensions, a 1024-wide
hidden representation, 10 residual layers, and dropout 0.2. They operate on
features produced by CLIP ViT-L/14.

Verify the downloaded files before use:

```text
409030f7b31e730cb7f84a64c23330ef37b4110fe4943ff54fdcaec62cf71d4a  image_encoder.pt
119e18fcd4e3d3bc120393af70d20079c26c7d184cb8083a4ab387d7e167404c  text_encoder.pt
```

The checkpoints are distributed as GitHub Release assets rather than being
stored in Git history, keeping ordinary clones lightweight.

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
