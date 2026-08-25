#!/usr/bin/env python
"""Build global, object, caption, and syntax-graph features. / 构建全局、目标、描述和句法图特征。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import spacy
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.data.feature_encoders import load_feature_encoder
from saita.data.alignment_features import build_alignment_samples, load_annotations, save_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, action="append", required=True)
    parser.add_argument("--object-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", choices=("clip", "longclip", "smartclip"), default="clip")
    parser.add_argument("--model-name", default="ViT-L/14")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--external-source", type=Path)
    parser.add_argument("--spacy-model", default="en_core_web_lg")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--object-id-strategy", choices=("stem", "coco"), default="stem")
    parser.add_argument("--allow-empty-objects", action="store_true")
    parser.add_argument("--skip-errors", action="store_true")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    records = load_annotations(args.annotations)[args.start : args.end]
    device = torch.device(args.device)
    encoder = load_feature_encoder(
        encoder_type=args.encoder,
        device=device,
        model_name=args.model_name,
        checkpoint=args.checkpoint,
        external_source=args.external_source,
    )
    nlp = spacy.load(args.spacy_model)
    samples, stats = build_alignment_samples(
        annotations=records,
        image_roots=args.image_root,
        object_root=args.object_root,
        encoder=encoder,
        nlp=nlp,
        object_id_strategy=args.object_id_strategy,
        require_objects=not args.allow_empty_objects,
        skip_errors=args.skip_errors,
    )
    save_samples(samples, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
