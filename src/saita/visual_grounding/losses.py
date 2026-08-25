"""Loss functions for dense visual grounding."""

from __future__ import annotations

import torch
from torch import nn


def dice_loss(
    logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6
) -> torch.Tensor:
    probabilities = torch.sigmoid(logits).flatten(start_dim=1)
    targets = targets.float().flatten(start_dim=1)
    intersection = (probabilities * targets).sum(dim=1)
    score = (2 * intersection + smooth) / (
        probabilities.sum(dim=1) + targets.sum(dim=1) + smooth
    )
    return 1 - score.mean()


class GroundingLoss(nn.Module):
    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bce = self.bce(logits, targets.float())
        dice = dice_loss(logits, targets)
        total = self.bce_weight * bce + self.dice_weight * dice
        return total, {"bce": bce, "dice": dice}
