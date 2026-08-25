"""Shared construction and checkpoint utilities for alignment stages."""

from __future__ import annotations

from pathlib import Path

import torch

from saita.models import GraphAttention, MappingNetwork, MultimodalAlignment
from saita.training.checkpoints import load_module_weights
from saita.training.contrastive_loss import SymmetricContrastiveLoss


def build_alignment_model(
    image_checkpoint: Path,
    text_checkpoint: Path,
    graph_checkpoint: Path,
    device: torch.device,
    input_dim: int = 768,
    hidden_dim: int = 1024,
    output_dim: int = 768,
    residual_layers: int = 10,
    dropout: float = 0.2,
    graph_heads: int = 3,
    graph_hidden_dim: int = 256,
    graph_attention_dim: int = 512,
    graph_layers: int = 3,
    cross_modal_hidden_dim: int = 512,
    cross_modal_attention_dim: int = 768,
    cross_modal_layers: int = 3,
    alignment_checkpoint: Path | None = None,
) -> MultimodalAlignment:
    image_encoder = MappingNetwork(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    )
    text_encoder = MappingNetwork(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    )
    graph_attention = GraphAttention(
        embedding_dim=output_dim,
        num_heads=graph_heads,
        feedforward_dim=graph_hidden_dim,
        attention_dim=graph_attention_dim,
        num_layers=graph_layers,
    )
    load_module_weights(image_encoder, image_checkpoint, device)
    load_module_weights(text_encoder, text_checkpoint, device)
    load_module_weights(graph_attention, graph_checkpoint, device)
    model = MultimodalAlignment(
        text_encoder=text_encoder,
        image_encoder=image_encoder,
        graph_attention=graph_attention,
        embedding_dim=output_dim,
        num_heads=graph_heads,
        feedforward_dim=cross_modal_hidden_dim,
        attention_dim=cross_modal_attention_dim,
        num_layers=cross_modal_layers,
    ).to(device)
    if alignment_checkpoint:
        load_module_weights(model, alignment_checkpoint, device)
    return model


def split_alignment_parameters(model: MultimodalAlignment):
    backbone = list(model.IM_model.parameters()) + list(model.TM_model.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    new_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in backbone_ids
    ]
    return backbone, new_parameters


def save_alignment_checkpoint(
    output_dir: Path,
    model: MultimodalAlignment,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    criterion: SymmetricContrastiveLoss,
    epoch: int,
    global_step: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.IM_model.state_dict(), output_dir / "image_encoder.pt")
    torch.save(model.TM_model.state_dict(), output_dir / "text_encoder.pt")
    torch.save(model.GA_model.state_dict(), output_dir / "graph_attention.pt")
    torch.save(model.state_dict(), output_dir / "alignment_model.pt")
    torch.save(
        {
            "epoch": epoch,
            "global_step": global_step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "contrastive_loss": criterion.state_dict(),
        },
        output_dir / "training_state.pt",
    )
