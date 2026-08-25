"""Training loop for the RCCF visual grounding model."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from saita.training.checkpoints import load_module_weights
from saita.training.initial_alignment import build_linear_scheduler
from saita.visual_grounding.dataset import GroundingDataset, collate_grounding
from saita.visual_grounding.losses import GroundingLoss
from saita.visual_grounding.rccf import RCCF


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_checkpoint(
    output_dir: Path,
    model: RCCF,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    average_loss: float,
    is_best: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "visual_grounding.pt")
    torch.save(
        {
            "epoch": epoch,
            "average_loss": average_loss,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        output_dir / "training_state.pt",
    )
    if is_best:
        torch.save(model.state_dict(), output_dir / "best_visual_grounding.pt")


def train_visual_grounding(
    data_paths: Sequence[Path],
    output_dir: Path,
    device: torch.device,
    epochs: int = 150,
    batch_size: int = 256,
    learning_rate: float = 2e-5,
    weight_decay: float = 1e-5,
    warmup_ratio: float = 0.02,
    final_lr_factor: float = 0.01,
    bce_weight: float = 1.0,
    dice_weight: float = 0.5,
    gradient_clip: float = 1.0,
    num_workers: int = 0,
    image_size: int = 224,
    seed: int = 42,
    initial_checkpoint: Path | None = None,
) -> None:
    _seed_everything(seed)
    dataset = GroundingDataset(data_paths, image_size=image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collate_grounding,
    )
    model = RCCF().to(device)
    if initial_checkpoint:
        load_module_weights(model, initial_checkpoint, device)
    criterion = GroundingLoss(bce_weight, dice_weight)
    optimizer = AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = build_linear_scheduler(
        optimizer,
        total_steps=epochs * len(loader),
        warmup_ratio=warmup_ratio,
        final_factor=final_lr_factor,
    )
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        progress = tqdm(loader, desc=f"Visual grounding epoch {epoch + 1}/{epochs}")
        for batch in progress:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                batch.images, batch.caption_embeddings, batch.token_lengths
            )
            loss, components = criterion(logits, batch.targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                bce=f"{components['bce'].item():.4f}",
                dice=f"{components['dice'].item():.4f}",
            )

        average_loss = running_loss / len(loader)
        is_best = average_loss < best_loss
        best_loss = min(best_loss, average_loss)
        _save_checkpoint(
            output_dir,
            model,
            optimizer,
            scheduler,
            epoch=epoch + 1,
            average_loss=average_loss,
            is_best=is_best,
        )
