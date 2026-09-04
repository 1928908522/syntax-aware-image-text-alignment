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
    <td align="center" width="50%"><img src="docs/assets/results/similarity_kde_distribution.png" alt="Positive and negative similarity KDE"><br><b>Positive and negative similarity KDE</b></td>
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

## Quantitative Results

All values below are transcribed from the current manuscript. R@K and NDCG@K
are reported as percentages; MRR and MedR retain their original scales. Higher
is better for every metric except MedR. In the main comparison, **bold** marks
the best result and <u>underlining</u> marks the second-best result within each
dataset.

### Table 1. Structural similarity of perturbation types

| Dataset | Perturbation | S_tri | S_TED | S_emb | S_struct | mu + 2sigma |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Flickr30k | LR | 0.33 | 0.60 | 0.58 | 0.52 | 0.41 |
| Flickr30k | NF | 0.69 | 0.75 | 0.70 | 0.71 | 0.41 |
| Flickr30k | PA | 0.37 | 0.60 | 0.64 | 0.56 | 0.41 |
| Flickr30k | TS | 0.39 | 0.63 | 0.62 | 0.56 | 0.41 |
| Flickr30k | FP | 0.71 | 0.70 | 0.98 | 0.84 | 0.41 |
| CC3M | LR | 0.46 | 0.70 | 0.78 | 0.68 | 0.46 |
| CC3M | NF | 0.58 | 0.67 | 0.82 | 0.72 | 0.46 |
| CC3M | PA | 0.28 | 0.52 | 0.69 | 0.54 | 0.46 |
| CC3M | TS | 0.32 | 0.59 | 0.70 | 0.57 | 0.46 |
| CC3M | FP | 0.15 | 0.25 | 0.81 | 0.51 | 0.46 |
| Visual Genome | LR | 0.42 | 0.62 | 0.78 | 0.65 | 0.39 |
| Visual Genome | NF | 0.59 | 0.58 | 0.82 | 0.70 | 0.39 |
| Visual Genome | PA | 0.25 | 0.45 | 0.68 | 0.51 | 0.39 |
| Visual Genome | TS | 0.32 | 0.52 | 0.71 | 0.57 | 0.39 |
| Visual Genome | FP | 0.17 | 0.23 | 0.80 | 0.51 | 0.39 |

LR: lexical replacement; NF: negation/logical flip; PA: phrase-level
antonym/paraphrase; TS: template-based substitution; FP: fuzzy perturbation.
The last column is the ordinary-hard-negative reference threshold for each
dataset.

### Table 2. Flickr30k standard and perturbed candidate pools

| Model | Candidate pool | R@1 | R@5 | R@10 | NDCG@1 | NDCG@5 | NDCG@10 | MRR | MedR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP | Standard | **85.1** | **92.7** | **94.6** | **85.1** | **89.4** | **90.0** | **0.88** | **1.0** |
| CLIP | Perturbed | 29.6 | 69.7 | 80.4 | 29.6 | 51.2 | 54.7 | 0.47 | 3.0 |
| SmartCLIP | Standard | **64.7** | **84.1** | **90.7** | **64.7** | **75.1** | **77.2** | **0.73** | **1.0** |
| SmartCLIP | Perturbed | 43.4 | 81.6 | 89.5 | 43.4 | 64.4 | 67.0 | 0.60 | 2.0 |
| LongCLIP | Standard | **60.2** | **81.3** | **88.3** | **60.2** | **71.3** | **73.6** | **0.69** | **1.0** |
| LongCLIP | Perturbed | 45.4 | 78.7 | 87.4 | 45.4 | 63.3 | 66.2 | 0.60 | 2.0 |
| MetaCLIP | Standard | **44.6** | **67.2** | **76.3** | **44.6** | **56.5** | **59.5** | **0.55** | **2.0** |
| MetaCLIP | Perturbed | 24.1 | 63.1 | 74.5 | 24.1 | 45.1 | 48.8 | 0.41 | 3.0 |
| OpenCLIP | Standard | **61.3** | **81.9** | **88.9** | **61.3** | **72.4** | **74.6** | **0.70** | **1.0** |
| OpenCLIP | Perturbed | 27.6 | 77.7 | 87.5 | 27.6 | 55.2 | 58.4 | 0.49 | 2.0 |
| BGE-VL | Standard | **42.8** | **67.0** | **76.6** | **42.8** | **55.7** | **58.8** | **0.54** | **2.0** |
| BGE-VL | Perturbed | 32.8 | 65.1 | 75.8 | 32.8 | 50.2 | 53.7 | 0.47 | 3.0 |
| VISTA | Standard | **19.7** | **42.6** | **53.2** | **19.7** | **31.2** | **34.8** | **0.30** | **9.0** |
| VISTA | Perturbed | 8.6 | 37.0 | 50.8 | 8.6 | 23.4 | 27.8 | 0.22 | 10.0 |

Bold values are better within the two candidate pools for the same model.

### Table 3. Main comparison on structurally perturbed test subsets

| Dataset | Model | R@1 | R@5 | R@10 | NDCG@1 | NDCG@5 | NDCG@10 | MRR | MedR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flickr30k | CLIP | 29.6 | 69.7 | 80.4 | 29.6 | 51.2 | 54.7 | 0.47 | 3.0 |
| Flickr30k | SmartCLIP | 43.4 | <u>81.6</u> | <u>89.5</u> | 43.4 | <u>64.4</u> | <u>67.0</u> | <u>0.60</u> | <u>2.0</u> |
| Flickr30k | LongCLIP | <u>45.4</u> | 78.7 | 87.4 | <u>45.4</u> | 63.3 | 66.2 | <u>0.60</u> | <u>2.0</u> |
| Flickr30k | MetaCLIP | 24.1 | 63.1 | 74.5 | 24.1 | 45.1 | 48.8 | 0.41 | 3.0 |
| Flickr30k | OpenCLIP | 27.6 | 77.7 | 87.5 | 27.6 | 55.2 | 58.4 | 0.49 | <u>2.0</u> |
| Flickr30k | BGE-VL | 32.8 | 65.1 | 75.8 | 32.8 | 50.2 | 53.7 | 0.47 | 3.0 |
| Flickr30k | VISTA | 8.6 | 37.0 | 50.8 | 8.6 | 23.4 | 27.8 | 0.22 | 10.0 |
| Flickr30k | Ours | **55.0** | **96.6** | **99.1** | **55.0** | **78.3** | **79.1** | **0.72** | **1.0** |
| CC3M | CLIP | 19.6 | 53.4 | 64.0 | 19.6 | 37.5 | 40.9 | 0.34 | 5.0 |
| CC3M | SmartCLIP | 24.9 | 58.1 | 67.9 | 24.9 | 42.6 | 45.8 | <u>0.50</u> | **2.0** |
| CC3M | LongCLIP | 27.0 | 57.3 | 67.2 | 27.0 | 43.1 | 46.3 | 0.40 | <u>4.0</u> |
| CC3M | MetaCLIP | <u>30.0</u> | <u>75.1</u> | <u>84.5</u> | <u>30.0</u> | <u>54.1</u> | <u>57.2</u> | 0.49 | **2.0** |
| CC3M | OpenCLIP | 25.4 | 64.4 | 74.7 | 25.4 | 46.3 | 49.7 | 0.49 | **2.0** |
| CC3M | BGE-VL | 22.4 | 46.5 | 55.3 | 22.4 | 35.4 | 38.1 | 0.33 | 7.0 |
| CC3M | VISTA | 12.0 | 34.3 | 44.1 | 12.0 | 23.7 | 26.9 | 0.22 | 16.0 |
| CC3M | Ours | **47.1** | **80.2** | **85.3** | **47.1** | **65.3** | **67.0** | **0.61** | **2.0** |
| Visual Genome | CLIP | 11.1 | 39.3 | 52.1 | 11.1 | 25.3 | 29.4 | 0.23 | 9.5 |
| Visual Genome | SmartCLIP | 14.7 | <u>42.6</u> | <u>57.5</u> | 14.7 | <u>29.4</u> | <u>34.2</u> | <u>0.28</u> | <u>8.0</u> |
| Visual Genome | LongCLIP | 14.9 | 41.9 | 55.6 | 14.9 | 28.6 | 33.0 | 0.27 | <u>8.0</u> |
| Visual Genome | MetaCLIP | 9.3 | 33.8 | 46.6 | 9.3 | 21.9 | 26.1 | 0.21 | 12.0 |
| Visual Genome | OpenCLIP | 10.1 | 37.4 | 53.6 | 10.1 | 24.2 | 29.4 | 0.23 | 9.0 |
| Visual Genome | BGE-VL | <u>17.7</u> | 39.3 | 51.8 | <u>17.7</u> | 29.0 | 33.0 | <u>0.28</u> | 9.0 |
| Visual Genome | VISTA | 5.4 | 31.0 | 45.0 | 5.4 | 18.0 | 22.6 | 0.17 | 13.0 |
| Visual Genome | Ours | **55.7** | **96.5** | **98.1** | **55.7** | **78.7** | **79.3** | **0.73** | **1.0** |

### Table 4. Compatibility with different base encoders

| Dataset | Model | R@1 | R@5 | R@10 | NDCG@1 | NDCG@5 | NDCG@10 | MRR | MedR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flickr30k | CLIP | 29.6 | 69.7 | 80.4 | 29.6 | 51.2 | 54.7 | 0.47 | 3.0 |
| Flickr30k | Ours (CLIP) | **59.2** | **91.4** | **94.1** | **59.2** | **77.5** | **78.4** | **0.73** | **1.0** |
| Flickr30k | SmartCLIP | 43.4 | 81.6 | 89.5 | 43.4 | 64.4 | 67.0 | 0.60 | 2.0 |
| Flickr30k | Ours (SmartCLIP) | **55.0** | **96.6** | **99.1** | **55.0** | **78.3** | **79.1** | **0.72** | **1.0** |
| Flickr30k | LongCLIP | 45.4 | 78.7 | 87.4 | 45.4 | 63.3 | 66.2 | 0.60 | 2.0 |
| Flickr30k | Ours (LongCLIP) | **50.1** | **94.4** | **98.5** | **50.1** | **74.6** | **76.0** | **0.68** | **1.0** |
| CC3M | CLIP | 19.6 | 53.4 | 64.0 | 19.6 | 37.5 | 40.9 | 0.34 | 5.0 |
| CC3M | Ours (CLIP) | **19.8** | **55.3** | **67.8** | **19.8** | **38.4** | **42.4** | **0.35** | **4.0** |
| CC3M | SmartCLIP | 24.9 | 58.1 | 67.9 | 24.9 | 42.6 | 45.8 | 0.50 | 2.0 |
| CC3M | Ours (SmartCLIP) | **47.1** | **80.2** | **85.3** | **47.1** | **65.3** | **67.0** | **0.61** | 2.0 |
| CC3M | LongCLIP | 27.0 | 57.3 | 67.2 | 27.0 | 43.1 | 46.3 | 0.40 | 4.0 |
| CC3M | Ours (LongCLIP) | **34.2** | **75.1** | **84.4** | **34.2** | **56.2** | **59.2** | **0.51** | **2.0** |
| Visual Genome | CLIP | 11.1 | 39.3 | 52.1 | 11.1 | 25.3 | 29.4 | 0.23 | 9.5 |
| Visual Genome | Ours (CLIP) | **13.1** | **43.7** | **61.5** | **13.1** | **28.8** | **34.6** | **0.28** | **7.0** |
| Visual Genome | SmartCLIP | 14.7 | 42.6 | 57.5 | 14.7 | 29.4 | 34.2 | 0.28 | 8.0 |
| Visual Genome | Ours (SmartCLIP) | **55.7** | **96.5** | **98.1** | **55.7** | **78.7** | **79.3** | **0.73** | **1.0** |
| Visual Genome | LongCLIP | 14.9 | 41.9 | 55.6 | 14.9 | 28.6 | 33.0 | 0.27 | 8.0 |
| Visual Genome | Ours (LongCLIP) | **45.3** | **93.2** | **97.3** | **45.3** | **71.6** | **73.0** | **0.65** | **2.0** |

Bold values indicate an improvement over the corresponding frozen base encoder.

### Table 5. Ablation of SFA and SRR on Flickr30k

| Base encoder and components | R@1 | R@5 | R@10 | NDCG@1 | NDCG@5 | NDCG@10 | MRR | MedR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmartCLIP + SFA | 34.2 | 79.5 | 89.2 | 34.2 | 58.5 | 61.7 | 0.53 | 2.0 |
| SmartCLIP + SRR | 21.7 | 58.9 | 72.3 | 21.7 | 41.2 | 45.6 | 0.38 | 4.0 |
| SmartCLIP + SFA + SRR | **55.0** | **96.6** | **99.1** | **55.0** | **78.3** | **79.1** | **0.72** | **1.0** |
| LongCLIP + SFA | 27.0 | 67.5 | 79.8 | 27.0 | 48.4 | 52.4 | 0.44 | 3.0 |
| LongCLIP + SRR | 23.8 | 61.9 | 74.2 | 23.8 | 44.0 | 48.1 | 0.40 | 3.0 |
| LongCLIP + SFA + SRR | **50.1** | **94.4** | **98.5** | **50.1** | **74.6** | **76.0** | **0.68** | **1.0** |
| CLIP + SFA | 56.0 | 89.8 | 92.2 | 56.0 | 75.0 | 76.1 | 0.70 | **1.0** |
| CLIP + SRR | 46.4 | 83.4 | 89.3 | 46.4 | 66.6 | 68.6 | 0.62 | 2.0 |
| CLIP + SFA + SRR | **59.2** | **91.4** | **94.1** | **59.2** | **77.5** | **78.4** | **0.73** | **1.0** |

Bold values mark the best result within each base-encoder group.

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
