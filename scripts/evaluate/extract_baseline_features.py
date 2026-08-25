#!/usr/bin/env python
"""Extract offline baseline features. / 提取并保存对比模型离线特征。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.evaluation.baseline_encoders import BaselineConfig, create_baseline_encoder
from saita.evaluation.feature_extraction import extract_features, load_evaluation_samples

BASELINES = ("clip", "smartclip", "longclip", "bge-vl", "metaclip", "openclip", "vista")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--model", choices=BASELINES, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-name")
    parser.add_argument("--pretrained")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--processor-name")
    parser.add_argument("--model-weight", type=Path)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    config = BaselineConfig(
        name=args.model,
        device=torch.device(args.device),
        model_name=args.model_name,
        pretrained=args.pretrained,
        checkpoint=args.checkpoint,
        source_root=args.source_root,
        processor_name=args.processor_name,
        model_weight=args.model_weight,
        normalize=not args.no_normalize,
    )
    samples = load_evaluation_samples(args.annotations, limit=args.limit)
    encoder = create_baseline_encoder(config)
    extract_features(samples, args.image_root, args.output, encoder)


if __name__ == "__main__":
    main()
