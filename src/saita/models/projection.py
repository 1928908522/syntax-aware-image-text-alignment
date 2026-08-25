"""Image and text feature mapping networks."""

from __future__ import annotations

import torch
from torch import nn


class MappingNetwork(nn.Module):
    """Residual MLP used as the trainable image-side or text-side encoder.

    Attribute names intentionally match the original implementation so that
    existing Stage 1 component checkpoints remain loadable.
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 1024,
        output_dim: int = 768,
        residual_layers: int = 10,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_dim != output_dim:
            raise ValueError("MappingNetwork requires input_dim == output_dim")

        self.norm_first = nn.LayerNorm(input_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.LeakyReLU(0.1)
        self.mlp = nn.ModuleList(
            [self._hidden_block(input_dim, hidden_dim, dropout)]
        )
        self.mlp.extend(
            self._hidden_block(hidden_dim, hidden_dim, dropout)
            for _ in range(residual_layers)
        )
        self.mlp.append(nn.Linear(hidden_dim, output_dim))

    @staticmethod
    def _hidden_block(
        input_dim: int, hidden_dim: int, dropout: float
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = features
        features = self.mlp[0](self.norm_first(features))
        for block in self.mlp[1:-1]:
            features = 0.5 * self.norm(block(features)) + features
        features = self.mlp[-1](features)
        return 0.5 * features + 0.5 * residual
