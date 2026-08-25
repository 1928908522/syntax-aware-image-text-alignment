"""Hard-negative alignment training. / 困难负样本对齐训练。"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from saita.training.model_setup import (
    build_alignment_model,
    save_alignment_checkpoint,
    split_alignment_parameters,
)
from saita.training.feature_datasets import (
    AlignmentFeatureDataset,
    collate_alignment_batch,
)
from saita.training.contrastive_loss import SymmetricContrastiveLoss
from saita.training.initial_alignment import build_linear_scheduler
from saita.training.grounded_dataset import GroundedFeatureDataset
from saita.training.hard_negative_losses import (
    HardNegativeContrastiveLoss,
    HardNegativeMarginLoss,
    build_hard_negative_mask,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_hard_negative_alignment(
    data_paths: Sequence[Path],
    output_dir: Path,
    image_checkpoint: Path,
    text_checkpoint: Path,
    graph_checkpoint: Path,
    device: torch.device,
    replacement_data_paths: Sequence[Path] | None = None,
    alignment_checkpoint: Path | None = None,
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
    backbone_learning_rate: float = 2e-5,
    new_module_learning_rate: float = 2e-5,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.05,
    temperature: float = 0.07,
    hard_negative_temperature: float = 0.1,
    hard_negative_weight: float = 5.0,
    hard_negative_margin: float = 0.3,
    hard_negative_topk: int = 3,
    global_loss_weight: float = 1.0,
    fine_loss_weight: float = 1.0,
    fusion_loss_weight: float = 0.5,
    margin_loss_weight: float = 0.5,
    gradient_clip: float = 1.0,
    num_workers: int = 0,
    seed: int = 42,
    require_replacement: bool = False,
    save_every_steps: int = 0,
) -> None:
    """Fine-tune Stage 2 alignment using hard negatives selected in-batch."""
    _seed_everything(seed)
    if replacement_data_paths:
        dataset = GroundedFeatureDataset(
            data_paths,
            replacement_data_paths,
            require_replacement=require_replacement,
        )
        print(
            f"Loaded {len(dataset)} samples; "
            f"matched {dataset.matched_samples} visual replacements"
        )
    else:
        if require_replacement:
            raise ValueError(
                "replacement_data_paths is required when require_replacement=True"
            )
        dataset = AlignmentFeatureDataset(data_paths, mode="graph")
        print(f"Loaded {len(dataset)} samples")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collate_alignment_batch,
    )
    model = build_alignment_model(
        image_checkpoint=image_checkpoint,
        text_checkpoint=text_checkpoint,
        graph_checkpoint=graph_checkpoint,
        alignment_checkpoint=alignment_checkpoint,
        device=device,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        output_dim=output_dim,
        residual_layers=residual_layers,
        dropout=dropout,
        graph_heads=graph_heads,
        graph_hidden_dim=graph_hidden_dim,
        graph_attention_dim=graph_attention_dim,
        graph_layers=graph_layers,
        cross_modal_hidden_dim=cross_modal_hidden_dim,
        cross_modal_attention_dim=cross_modal_attention_dim,
        cross_modal_layers=cross_modal_layers,
    )
    contrastive_loss = SymmetricContrastiveLoss(temperature).to(device)
    fusion_loss = HardNegativeContrastiveLoss(
        hard_negative_temperature, hard_negative_weight
    ).to(device)
    margin_loss = HardNegativeMarginLoss(hard_negative_margin).to(device)
    backbone, new_parameters = split_alignment_parameters(model)
    optimizer = AdamW(
        [
            {"params": backbone, "lr": backbone_learning_rate},
            {"params": new_parameters, "lr": new_module_learning_rate},
            {
                "params": contrastive_loss.parameters(),
                "lr": new_module_learning_rate,
                "weight_decay": 0.0,
            },
        ],
        weight_decay=weight_decay,
    )
    scheduler = build_linear_scheduler(optimizer, epochs * len(loader), warmup_ratio)
    global_step = 0

    for epoch in range(epochs):
        model.train()
        progress = tqdm(loader, desc=f"Stage 3 epoch {epoch + 1}/{epochs}")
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
            hard_negative_mask = build_hard_negative_mask(
                output.image_fine.detach(),
                output.text_fine.detach(),
                topk=hard_negative_topk,
            )
            global_loss = contrastive_loss(
                output.image_global, output.text_global
            )
            fine_loss = contrastive_loss(output.image_fine, output.text_fine)
            fusion = fusion_loss(
                output.image_fine, output.text_fine, hard_negative_mask
            )
            margin = margin_loss(
                output.image_global, output.text_global, hard_negative_mask
            )
            total_loss = (
                global_loss_weight * global_loss
                + fine_loss_weight * fine_loss
                + fusion_loss_weight * fusion
                + margin_loss_weight * margin
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            global_step += 1
            progress.set_postfix(
                loss=f"{total_loss.item():.4f}",
                global_loss=f"{global_loss.item():.4f}",
                fine_loss=f"{fine_loss.item():.4f}",
                fusion_loss=f"{fusion.item():.4f}",
                margin_loss=f"{margin.item():.4f}",
            )
            if save_every_steps and global_step % save_every_steps == 0:
                save_alignment_checkpoint(
                    output_dir,
                    model,
                    optimizer,
                    scheduler,
                    contrastive_loss,
                    epoch + 1,
                    global_step,
                )

        save_alignment_checkpoint(
            output_dir,
            model,
            optimizer,
            scheduler,
            contrastive_loss,
            epoch + 1,
            global_step,
        )
