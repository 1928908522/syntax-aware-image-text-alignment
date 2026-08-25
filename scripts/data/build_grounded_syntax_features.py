#!/usr/bin/env python
"""Build syntax graphs with visually enhanced noun nodes. / 构建视觉增强的名词句法节点。"""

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
from saita.data.alignment_features import load_annotations
from saita.data.grounded_syntax import build_grounded_syntax_features, save_grounded_syntax_features
from saita.models import MappingNetwork
from saita.training.checkpoints import load_module_weights
from saita.visual_grounding import RCCF


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grounding-checkpoint", type=Path, required=True)
    parser.add_argument("--image-mapping-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--encoder", choices=("clip", "longclip", "smartclip"), default="clip"
    )
    parser.add_argument("--model-name", default="ViT-L/14")
    parser.add_argument("--encoder-checkpoint", type=Path)
    parser.add_argument("--external-source", type=Path)
    parser.add_argument("--spacy-model", default="en_core_web_lg")
    parser.add_argument("--input-dim", type=int, default=768)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--output-dim", type=int, default=768)
    parser.add_argument("--residual-layers", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--noun-tags", nargs="+", default=["NN", "NNS"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--skip-errors", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    encoder = load_feature_encoder(
        encoder_type=args.encoder,
        device=device,
        model_name=args.model_name,
        checkpoint=args.encoder_checkpoint,
        external_source=args.external_source,
    )
    grounding_model = RCCF().to(device)
    load_module_weights(grounding_model, args.grounding_checkpoint, device)
    grounding_model.eval()
    image_mapping = MappingNetwork(
        args.input_dim,
        args.hidden_dim,
        args.output_dim,
        args.residual_layers,
        args.dropout,
    ).to(device)
    load_module_weights(image_mapping, args.image_mapping_checkpoint, device)
    image_mapping.eval()
    nlp = spacy.load(args.spacy_model)
    annotations = load_annotations(args.annotations)[args.start : args.end]
    replacements, stats = build_grounded_syntax_features(
        annotations=annotations,
        image_roots=args.image_root,
        nlp=nlp,
        feature_encoder=encoder,
        grounding_model=grounding_model,
        image_mapping=image_mapping,
        device=device,
        noun_tags=frozenset(args.noun_tags),
        image_size=args.image_size,
        skip_errors=args.skip_errors,
    )
    save_grounded_syntax_features(replacements, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
