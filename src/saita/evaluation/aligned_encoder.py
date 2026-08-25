"""Offline encoder for features produced by the proposed mapping networks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch.nn import functional as F

from saita.evaluation.feature_extraction import FeatureEncoder
from saita.models import MappingNetwork
from saita.training.checkpoints import load_module_weights


class ProjectedFeatureEncoder:
    """Apply trained image/text mappings to raw frozen baseline features."""

    def __init__(
        self,
        base_encoder: FeatureEncoder,
        image_checkpoint: Path,
        text_checkpoint: Path,
        device: torch.device,
        input_dim: int = 768,
        hidden_dim: int = 1024,
        output_dim: int = 768,
        residual_layers: int = 10,
        dropout: float = 0.2,
    ) -> None:
        self.base_encoder = base_encoder
        self.image_mapping = MappingNetwork(
            input_dim, hidden_dim, output_dim, residual_layers, dropout
        ).to(device)
        self.text_mapping = MappingNetwork(
            input_dim, hidden_dim, output_dim, residual_layers, dropout
        ).to(device)
        load_module_weights(self.image_mapping, image_checkpoint, device)
        load_module_weights(self.text_mapping, text_checkpoint, device)
        self.image_mapping.eval()
        self.text_mapping.eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        mapped = self.image_mapping(self.base_encoder.encode_image(image_path))
        return F.normalize(mapped, dim=-1)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        mapped = self.text_mapping(self.base_encoder.encode_text(texts))
        return F.normalize(mapped, dim=-1)
