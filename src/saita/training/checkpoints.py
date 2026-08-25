"""Shared checkpoint helpers. / 通用模型权重管理工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def load_module_weights(
    module: nn.Module, checkpoint: Path, device: torch.device
) -> None:
    state: Any = torch.load(
        checkpoint, map_location=device, weights_only=False
    )
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {checkpoint}")
    if state and all(key.startswith("module.") for key in state):
        state = {key[len("module."):]: value for key, value in state.items()}
    module.load_state_dict(state)


def save_component_checkpoint(
    output_dir: Path,
    epoch: int,
    image_encoder: nn.Module,
    text_encoder: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loss: nn.Module,
    graph_attention: nn.Module | None = None,
    step: int | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(image_encoder.state_dict(), output_dir / "image_encoder.pt")
    torch.save(text_encoder.state_dict(), output_dir / "text_encoder.pt")
    if graph_attention is not None:
        torch.save(graph_attention.state_dict(), output_dir / "graph_attention.pt")

    state = {
        "epoch": epoch,
        "step": step,
        "image_encoder": image_encoder.state_dict(),
        "text_encoder": text_encoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "loss": loss.state_dict(),
    }
    if graph_attention is not None:
        state["graph_attention"] = graph_attention.state_dict()
    torch.save(state, output_dir / "training_state.pt")
