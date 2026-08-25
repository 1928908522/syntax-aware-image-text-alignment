#!/usr/bin/env python
"""Measure syntax and semantic dataset similarity. / 统计数据集的句法与语义相似度。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.evaluation.dataset_statistics import (
    DatasetPairScorer,
    analyze_dataset_similarity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--spacy-model", default="en_core_web_lg")
    parser.add_argument("--semantic-model", required=True)
    parser.add_argument("--nli-model")
    parser.add_argument("--nli-device", type=int, default=-1)
    parser.add_argument("--output", type=Path)
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    scorer = DatasetPairScorer(
        args.spacy_model,
        args.semantic_model,
        args.nli_model,
        args.nli_device,
    )
    report = analyze_dataset_similarity(args.annotations, scorer)
    serialized = json.dumps(report.to_dict(), indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")


if __name__ == "__main__":
    main()
