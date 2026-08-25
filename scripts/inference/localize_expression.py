#!/usr/bin/env python
"""Localize a text expression in an image. / 定位文本表达对应的图像区域。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.training.checkpoints import load_module_weights
from saita.visual_grounding import RCCF, apply_grounding_mask, predict_mask
from saita.visual_grounding.text_encoders import load_text_encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--expression", required=True)
    parser.add_argument("--grounding-checkpoint", type=Path, required=True)
    parser.add_argument("--mask-output", type=Path, required=True)
    parser.add_argument("--masked-image-output", type=Path, required=True)
    parser.add_argument(
        "--text-encoder",
        choices=("sentence-transformer", "clip", "longclip", "smartclip"),
        default="clip",
    )
    parser.add_argument("--model-name", default="ViT-L/14")
    parser.add_argument("--text-checkpoint", type=Path)
    parser.add_argument("--external-source", type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    text_encoder = load_text_encoder(
        encoder_type=args.text_encoder,
        device=device,
        model_name=args.model_name,
        checkpoint=args.text_checkpoint,
        external_source=args.external_source,
    )
    tokens = args.expression.split()
    embeddings = torch.stack(
        [text_encoder.encode_text(token).squeeze(0).float() for token in tokens]
    )
    model = RCCF().to(device)
    load_module_weights(model, args.grounding_checkpoint, device)
    model.eval()

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    mask = predict_mask(model, image, embeddings, device, args.image_size)
    masked_image = apply_grounding_mask(image, mask, args.image_size)

    args.mask_output.parent.mkdir(parents=True, exist_ok=True)
    args.masked_image_output.parent.mkdir(parents=True, exist_ok=True)
    mask_image = Image.fromarray(
        np.clip(mask.numpy() * 255, 0, 255).astype(np.uint8)
    )
    mask_image.save(args.mask_output)
    masked_image.save(args.masked_image_output)


if __name__ == "__main__":
    main()
