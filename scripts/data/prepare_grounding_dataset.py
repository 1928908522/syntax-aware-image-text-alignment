#!/usr/bin/env python
"""Prepare RefCOCO-style RCCF training data. / 准备 RCCF 视觉定位训练数据。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.visual_grounding.dataset import (
    prepare_grounding_samples,
    save_grounding_samples,
)
from saita.visual_grounding.text_encoders import load_text_encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--text-encoder",
        choices=("sentence-transformer", "clip", "longclip", "smartclip"),
        default="sentence-transformer",
    )
    parser.add_argument(
        "--model-name", default="sentence-transformers/all-mpnet-base-v2"
    )
    parser.add_argument("--text-checkpoint", type=Path)
    parser.add_argument("--external-source", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--skip-errors", action="store_true")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    encoder = load_text_encoder(
        encoder_type=args.text_encoder,
        device=device,
        model_name=args.model_name,
        checkpoint=args.text_checkpoint,
        external_source=args.external_source,
    )
    samples, stats = prepare_grounding_samples(
        annotation_path=args.annotations,
        image_roots=args.image_root,
        text_encoder=encoder,
        start=args.start,
        end=args.end,
        image_size=args.image_size,
        skip_errors=args.skip_errors,
    )
    save_grounding_samples(samples, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
