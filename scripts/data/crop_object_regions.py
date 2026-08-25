#!/usr/bin/env python
"""Detect and crop object regions from images. / 检测并裁剪图像目标区域。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.data.object_detection import crop_objects, iter_images, load_detector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--min-area", type=int, default=32 * 32)
    parser.add_argument("--id-strategy", choices=("stem", "coco"), default="stem")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = load_detector(args.checkpoint, device)
    stats = crop_objects(
        image_paths=iter_images(args.image_dir, args.recursive),
        output_dir=args.output_dir,
        model=model,
        device=device,
        confidence_threshold=args.confidence,
        min_area=args.min_area,
        id_strategy=args.id_strategy,
        overwrite=args.overwrite,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
