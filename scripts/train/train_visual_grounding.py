#!/usr/bin/env python
"""Train the RCCF visual grounding model. / 训练 RCCF 像素级视觉定位模型。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.visual_grounding.trainer import train_visual_grounding


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.02)
    parser.add_argument("--final-lr-factor", type=float, default=0.01)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    train_visual_grounding(
        data_paths=args.data,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        final_lr_factor=args.final_lr_factor,
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        gradient_clip=args.gradient_clip,
        num_workers=args.num_workers,
        image_size=args.image_size,
        seed=args.seed,
        initial_checkpoint=args.initial_checkpoint,
    )


if __name__ == "__main__":
    main()
