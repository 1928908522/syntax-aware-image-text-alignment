"""Text encoder adapters for visual grounding data and inference."""

from __future__ import annotations

from pathlib import Path

import torch

from saita.data.feature_encoders import FeatureEncoder, load_feature_encoder


class SentenceTransformerEncoder:
    def __init__(
        self, model_name_or_path: str, device: torch.device
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for this text encoder"
            ) from exc
        self.model = SentenceTransformer(model_name_or_path, device=str(device))

    def encode_text(self, text: str) -> torch.Tensor:
        return self.model.encode(text, convert_to_tensor=True).detach().cpu()


def load_text_encoder(
    encoder_type: str,
    device: torch.device,
    model_name: str,
    checkpoint: Path | None = None,
    external_source: Path | None = None,
) -> FeatureEncoder | SentenceTransformerEncoder:
    if encoder_type == "sentence-transformer":
        return SentenceTransformerEncoder(model_name, device)
    return load_feature_encoder(
        encoder_type=encoder_type,
        device=device,
        model_name=model_name,
        checkpoint=checkpoint,
        external_source=external_source,
    )
