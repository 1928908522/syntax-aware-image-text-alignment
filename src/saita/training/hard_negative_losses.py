"""Hard-negative training objectives. / 困难负样本训练目标。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def build_hard_negative_mask(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    topk: int = 3,
) -> torch.Tensor:
    batch_size = image_features.shape[0]
    mask = torch.zeros(
        batch_size,
        batch_size,
        device=image_features.device,
        dtype=image_features.dtype,
    )
    if batch_size < 2 or topk <= 0:
        return mask
    count = min(topk, batch_size - 1)
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    similarities = image_features @ text_features.transpose(0, 1)
    similarities.fill_diagonal_(-torch.inf)
    indices = torch.topk(similarities, k=count, dim=1).indices
    rows = torch.arange(batch_size, device=image_features.device).unsqueeze(1)
    mask[rows, indices] = 1
    return mask


class HardNegativeContrastiveLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, negative_weight: float = 5.0):
        super().__init__()
        if temperature <= 0 or negative_weight < 1:
            raise ValueError("Invalid hard-negative loss configuration")
        self.temperature = temperature
        self.log_negative_weight = math.log(negative_weight)

    def forward(self, image_features, text_features, hard_negative_mask):
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        logits = image_features @ text_features.transpose(0, 1)
        logits = logits / self.temperature
        image_logits = logits + hard_negative_mask * self.log_negative_weight
        text_logits = logits.transpose(0, 1) + (
            hard_negative_mask.transpose(0, 1) * self.log_negative_weight
        )
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (
            F.cross_entropy(image_logits, labels)
            + F.cross_entropy(text_logits, labels)
        )


class HardNegativeMarginLoss(nn.Module):
    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, image_features, text_features, hard_negative_mask):
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        similarities = image_features @ text_features.transpose(0, 1)
        positives = torch.diagonal(similarities).unsqueeze(1)
        penalties = F.relu(similarities - positives + self.margin)
        selected = penalties * hard_negative_mask
        count = hard_negative_mask.sum()
        if count.item() == 0:
            return similarities.sum() * 0
        return selected.sum() / count
