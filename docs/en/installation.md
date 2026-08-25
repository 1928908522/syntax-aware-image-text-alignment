# Installation and Dependencies

## Requirements

- Python 3.8 or later; Python 3.10 is recommended.
- PyTorch 2.0 or later.
- CUDA is optional for tests but strongly recommended for feature extraction
  and training.

Create an isolated environment and install the local package:

```bash
conda create -n saita python=3.10 -y
conda activate saita
pip install -e .
```

The core installation includes PyTorch, torchvision, NumPy, Pillow,
scikit-learn, spaCy, and tqdm.

## Optional Components

Install only what your workflow needs:

```bash
# OpenAI CLIP backbone
pip install -e ".[clip]"

# OpenCLIP and MetaCLIP backends
pip install -e ".[openclip]"

# BGE-VL and transformer-based models
pip install -e ".[transformers]"

# Dataset statistics and syntax correlation
pip install -e ".[evaluation]"

# Experiment figures
pip install -e ".[figures]"
```

Install the English dependency parser separately:

```bash
python -m spacy download en_core_web_lg
```

SmartCLIP, LongCLIP, and VISTA are external research repositories. Their
source directories and checkpoints are supplied through command-line options;
they are not vendored here.

## Device Selection

Commands select CUDA when available and otherwise use CPU. Override this with
`--device cpu`, `--device cuda`, or a specific device such as
`--device cuda:0`. NLI evaluation uses `--nli-device`, where `-1` means CPU.

## Installation Check

```bash
python -c "import saita; print(saita.__version__)"
python -m unittest discover -s tests -v
python scripts/train/train_global_alignment.py --help
```

The unit tests use synthetic tensors and temporary files. A successful test
run verifies package imports, data collation, model forward passes, losses,
checkpoint output, evaluation metrics, and visual grounding shapes.

## Reproducibility Notes

- Keep backbone type and embedding dimension consistent across feature
  extraction, training, and evaluation.
- CLIP ViT-L/14 features use dimension `768` in the released configuration.
- Set `--seed` for training and plotting commands.
- Record the exact external model commit and checkpoint used for each baseline.
- Dataset and model downloads may require network access; the repository does
  not download research assets automatically except when a backend library does
  so explicitly.
