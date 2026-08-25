"""Adapters for frozen image-text feature encoders."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

import torch
from PIL import Image


class FeatureEncoder(Protocol):
    """Interface required by the Stage 1 feature builder."""

    def encode_image(self, image: Image.Image) -> torch.Tensor: ...

    def encode_text(self, text: str) -> torch.Tensor: ...


class ClipFamilyEncoder:
    """Uniform adapter for OpenAI CLIP, LongCLIP, and SmartCLIP."""

    def __init__(self, model, preprocess, tokenize, device: torch.device) -> None:
        self.model = model.eval()
        self.preprocess = preprocess
        self.tokenize = tokenize
        self.device = device

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        return self.model.encode_image(inputs).detach().cpu()

    @torch.inference_mode()
    def encode_text(self, text: str) -> torch.Tensor:
        inputs = self.tokenize([text]).to(self.device)
        return self.model.encode_text(inputs).detach().cpu()


def load_feature_encoder(
    encoder_type: str,
    device: torch.device,
    model_name: str = "ViT-L/14",
    checkpoint: Path | None = None,
    external_source: Path | None = None,
) -> FeatureEncoder:
    """Load a frozen feature encoder without embedding local paths in code."""
    if encoder_type == "clip":
        try:
            import clip
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI CLIP is not installed. Install the project's 'clip' extra."
            ) from exc
        model, preprocess = clip.load(model_name, device=device)
        return ClipFamilyEncoder(model, preprocess, clip.tokenize, device)

    if encoder_type not in {"longclip", "smartclip"}:
        raise ValueError(f"Unsupported encoder type: {encoder_type}")
    if checkpoint is None or external_source is None:
        raise ValueError(
            f"{encoder_type} requires both --checkpoint and --external-source"
        )

    source = str(external_source.resolve())
    if source not in sys.path:
        sys.path.insert(0, source)
    try:
        from model import longclip
    except ImportError as exc:
        raise RuntimeError(
            f"Could not import model.longclip from {external_source}"
        ) from exc

    model, preprocess = longclip.load(str(checkpoint), device=device)
    return ClipFamilyEncoder(model, preprocess, longclip.tokenize, device)
