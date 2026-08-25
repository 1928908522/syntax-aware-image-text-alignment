#!/usr/bin/env python
"""Train global image-text projection encoders. / 训练全局图文投影编码器。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.training.initial_alignment import train_global_alignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--input-dim", type=int, default=768)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--output-dim", type=int, default=768)
    parser.add_argument("--residual-layers", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-checkpoint", type=Path)
    parser.add_argument("--text-checkpoint", type=Path)
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    train_global_alignment(
        data_paths=args.data,
        output_dir=args.output_dir,
        device=torch.device(args.device),
        epochs=args.epochs,
        batch_size=args.batch_size,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        residual_layers=args.residual_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        temperature=args.temperature,
        gradient_clip=args.gradient_clip,
        num_workers=args.num_workers,
        seed=args.seed,
        image_checkpoint=args.image_checkpoint,
        text_checkpoint=args.text_checkpoint,
    )


if __name__ == "__main__":
    main()
