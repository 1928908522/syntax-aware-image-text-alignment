#!/usr/bin/env python
"""Train syntax-aware fine-grained alignment. / 训练句法感知的细粒度对齐模型。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.path_config import add_path_config_argument, parse_args_with_paths

from saita.training.initial_alignment import train_syntax_alignment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_config_argument(parser)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-checkpoint", type=Path, required=True)
    parser.add_argument("--text-checkpoint", type=Path, required=True)
    parser.add_argument("--graph-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--input-dim", type=int, default=768)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--output-dim", type=int, default=768)
    parser.add_argument("--residual-layers", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--graph-heads", type=int, default=3)
    parser.add_argument("--graph-hidden-dim", type=int, default=256)
    parser.add_argument("--graph-attention-dim", type=int, default=512)
    parser.add_argument("--graph-layers", type=int, default=3)
    parser.add_argument("--cross-modal-hidden-dim", type=int, default=512)
    parser.add_argument("--cross-modal-attention-dim", type=int, default=768)
    parser.add_argument("--cross-modal-layers", type=int, default=3)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-5)
    parser.add_argument("--new-module-learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--global-loss-weight", type=float, default=1.0)
    parser.add_argument("--fine-loss-weight", type=float, default=1.0)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parse_args_with_paths(parser)


def main() -> None:
    args = parse_args()
    train_syntax_alignment(
        data_paths=args.data,
        output_dir=args.output_dir,
        image_checkpoint=args.image_checkpoint,
        text_checkpoint=args.text_checkpoint,
        graph_checkpoint=args.graph_checkpoint,
        device=torch.device(args.device),
        epochs=args.epochs,
        batch_size=args.batch_size,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        residual_layers=args.residual_layers,
        dropout=args.dropout,
        graph_heads=args.graph_heads,
        graph_hidden_dim=args.graph_hidden_dim,
        graph_attention_dim=args.graph_attention_dim,
        graph_layers=args.graph_layers,
        cross_modal_hidden_dim=args.cross_modal_hidden_dim,
        cross_modal_attention_dim=args.cross_modal_attention_dim,
        cross_modal_layers=args.cross_modal_layers,
        backbone_learning_rate=args.backbone_learning_rate,
        new_module_learning_rate=args.new_module_learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        temperature=args.temperature,
        global_loss_weight=args.global_loss_weight,
        fine_loss_weight=args.fine_loss_weight,
        gradient_clip=args.gradient_clip,
        num_workers=args.num_workers,
        seed=args.seed,
        save_every_steps=args.save_every_steps,
    )


if __name__ == "__main__":
    main()
