"""Global and syntax-aware alignment training. / 全局与句法感知对齐训练。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from saita.models import GraphAttention, MappingNetwork, MultimodalAlignment
from saita.training.checkpoints import load_module_weights, save_component_checkpoint
from saita.training.feature_datasets import (
    AlignmentFeatureDataset,
    collate_alignment_batch,
)
from saita.training.contrastive_loss import SymmetricContrastiveLoss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_linear_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    final_factor: float = 0.1,
) -> LambdaLR:
    if total_steps <= 0:
        raise ValueError("Training requires at least one optimizer step")
    warmup_steps = int(total_steps * warmup_ratio)

    def scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return max(step, 1) / warmup_steps
        decay_steps = max(total_steps - warmup_steps, 1)
        progress = min(max(step - warmup_steps, 0) / decay_steps, 1.0)
        return 1.0 - progress * (1.0 - final_factor)

    return LambdaLR(optimizer, scale)


def _build_mapping_network(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    residual_layers: int,
    dropout: float,
) -> MappingNetwork:
    return MappingNetwork(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        residual_layers=residual_layers,
        dropout=dropout,
    )


def train_global_alignment(
    data_paths: Sequence[Path],
    output_dir: Path,
    device: torch.device,
    epochs: int = 7,
    batch_size: int = 256,
    input_dim: int = 768,
    hidden_dim: int = 1024,
    output_dim: int = 768,
    residual_layers: int = 10,
    dropout: float = 0.2,
    learning_rate: float = 8e-4,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.05,
    temperature: float = 0.07,
    gradient_clip: float = 1.0,
    num_workers: int = 0,
    seed: int = 42,
    image_checkpoint: Path | None = None,
    text_checkpoint: Path | None = None,
) -> None:
    seed_everything(seed)
    dataset = AlignmentFeatureDataset(data_paths, mode="global")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    image_encoder = _build_mapping_network(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    ).to(device)
    text_encoder = _build_mapping_network(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    ).to(device)
    if image_checkpoint:
        load_module_weights(image_encoder, image_checkpoint, device)
    if text_checkpoint:
        load_module_weights(text_encoder, text_checkpoint, device)

    criterion = SymmetricContrastiveLoss(temperature).to(device)
    optimizer = AdamW(
        [
            {"params": image_encoder.parameters()},
            {"params": text_encoder.parameters()},
            {"params": criterion.parameters(), "weight_decay": 0.0},
        ],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = build_linear_scheduler(
        optimizer, epochs * len(loader), warmup_ratio
    )

    for epoch in range(epochs):
        image_encoder.train()
        text_encoder.train()
        progress = tqdm(loader, desc=f"Stage 1-1 epoch {epoch + 1}/{epochs}")
        for image_features, text_features in progress:
            image_features = image_features.to(device, non_blocking=True)
            text_features = text_features.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            image_output = image_encoder(image_features)
            text_output = text_encoder(text_features)
            loss = criterion(image_output, text_output)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(image_encoder.parameters(), gradient_clip)
            torch.nn.utils.clip_grad_norm_(text_encoder.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            progress.set_postfix(loss=f"{loss.item():.4f}")

        save_component_checkpoint(
            output_dir,
            epoch=epoch + 1,
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            optimizer=optimizer,
            scheduler=scheduler,
            loss=criterion,
        )


def train_syntax_alignment(
    data_paths: Sequence[Path],
    output_dir: Path,
    image_checkpoint: Path,
    text_checkpoint: Path,
    device: torch.device,
    epochs: int = 1,
    batch_size: int = 128,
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
    backbone_learning_rate: float = 1e-5,
    new_module_learning_rate: float = 2e-3,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.05,
    temperature: float = 0.07,
    global_loss_weight: float = 1.0,
    fine_loss_weight: float = 1.0,
    gradient_clip: float = 1.0,
    num_workers: int = 0,
    seed: int = 42,
    graph_checkpoint: Path | None = None,
    save_every_steps: int = 0,
) -> None:
    seed_everything(seed)
    dataset = AlignmentFeatureDataset(data_paths, mode="graph")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collate_alignment_batch,
    )
    image_encoder = _build_mapping_network(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    )
    text_encoder = _build_mapping_network(
        input_dim, hidden_dim, output_dim, residual_layers, dropout
    )
    load_module_weights(image_encoder, image_checkpoint, device)
    load_module_weights(text_encoder, text_checkpoint, device)
    graph_attention = GraphAttention(
        embedding_dim=output_dim,
        num_heads=graph_heads,
        feedforward_dim=graph_hidden_dim,
        attention_dim=graph_attention_dim,
        num_layers=graph_layers,
    )
    if graph_checkpoint:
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
    criterion = SymmetricContrastiveLoss(temperature).to(device)
    backbone_parameters = list(model.IM_model.parameters()) + list(
        model.TM_model.parameters()
    )
    backbone_ids = {id(parameter) for parameter in backbone_parameters}
    new_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in backbone_ids
    ]
    optimizer = AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": backbone_learning_rate,
            },
            {"params": new_parameters, "lr": new_module_learning_rate},
            {
                "params": criterion.parameters(),
                "lr": new_module_learning_rate,
                "weight_decay": 0.0,
            },
        ],
        weight_decay=weight_decay,
    )
    scheduler = build_linear_scheduler(
        optimizer, epochs * len(loader), warmup_ratio
    )
    global_step = 0

    for epoch in range(epochs):
        model.train()
        progress = tqdm(loader, desc=f"Stage 1-2 epoch {epoch + 1}/{epochs}")
        for batch in progress:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                batch.graphs,
                batch.node_features,
                batch.root_nodes,
                batch.caption_features,
                batch.image_features,
                batch.object_features,
            )
            global_loss = criterion(output.image_global, output.text_global)
            fine_loss = criterion(output.image_fine, output.text_fine)
            loss = global_loss_weight * global_loss + fine_loss_weight * fine_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                global_loss=f"{global_loss.item():.4f}",
                fine_loss=f"{fine_loss.item():.4f}",
            )

            if save_every_steps and global_step % save_every_steps == 0:
                save_component_checkpoint(
                    output_dir,
                    epoch=epoch + 1,
                    step=global_step,
                    image_encoder=model.IM_model,
                    text_encoder=model.TM_model,
                    graph_attention=model.GA_model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loss=criterion,
                )

        save_component_checkpoint(
            output_dir,
            epoch=epoch + 1,
            step=global_step,
            image_encoder=model.IM_model,
            text_encoder=model.TM_model,
            graph_attention=model.GA_model,
            optimizer=optimizer,
            scheduler=scheduler,
            loss=criterion,
        )
