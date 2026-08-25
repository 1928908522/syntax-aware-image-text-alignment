# Repository Structure and Naming

```text
syntax-aware-image-text-alignment/
|-- configs/
|   `-- paths.example.json     # Shared path-registry template
|-- docs/
|   |-- en/                     # English reproduction guides
|   `-- zh-CN/                  # Chinese reproduction guides
|-- scripts/
|   |-- data/                   # Dataset and feature construction
|   |-- train/                  # Training entry points
|   |-- evaluate/               # Feature extraction, metrics, and figures
|   `-- inference/              # Standalone inference tools
|-- src/saita/
|   |-- data/                   # Data parsing and syntax feature builders
|   |-- models/                 # Projection, graph, and alignment modules
|   |-- training/               # Trainers, losses, datasets, checkpoints
|   |-- visual_grounding/       # RCCF training and inference
|   `-- evaluation/             # Offline evaluation implementation
|-- tests/                      # Dataset-free unit and smoke tests
|-- pyproject.toml
|-- README.md
`-- README_zh-CN.md
```

File names describe behavior rather than historical experiment order. For
example, `train_global_alignment.py` replaces `train_stage1_1.py`, while
`train_hard_negative_alignment.py` replaces the ambiguous `train_stage3.py`.
Stage labels remain in the documentation because they describe the paper's
method pipeline.

## Generated Files

Do not commit raw datasets, generated `.pt` features, model checkpoints, or
result images. A recommended external workspace is:

```text
workspace/
|-- datasets/
|-- features/
|-- checkpoints/
`-- results/
```

Every command accepts explicit paths. The repository `.gitignore` also excludes
common generated artifacts.

## Public Package

Install with `pip install -e .` and import reusable components from `saita`.
Scripts only parse command-line arguments and delegate work to the package,
which keeps the core implementation testable.
