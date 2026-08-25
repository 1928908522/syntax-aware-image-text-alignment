"""Symmetric contrastive objectives. / 对称对比学习目标。"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SymmetricContrastiveLoss(nn.Module):
    """CLIP-style symmetric image-to-text and text-to-image loss."""

    def __init__(
        self, temperature: float = 0.07, learnable_temperature: bool = True
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        initial_scale = torch.tensor(math.log(1.0 / temperature))
        if learnable_temperature:
            self.logit_scale = nn.Parameter(initial_scale)
        else:
            self.register_buffer("logit_scale", initial_scale)

    def forward(
        self, image_features: torch.Tensor, text_features: torch.Tensor
    ) -> torch.Tensor:
        if image_features.ndim != 2 or text_features.ndim != 2:
            raise ValueError("Contrastive features must have shape [batch, dimension]")
        if image_features.shape != text_features.shape:
            raise ValueError("Image and text feature shapes must match")

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = image_features @ text_features.transpose(0, 1) * scale
        labels = torch.arange(logits.shape[0], device=logits.device)
        image_loss = F.cross_entropy(logits, labels)
        text_loss = F.cross_entropy(logits.transpose(0, 1), labels)
        return 0.5 * (image_loss + text_loss)
