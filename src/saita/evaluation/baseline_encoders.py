"""Lazy-loading adapters for the baseline vision-language encoders."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.nn import functional as F


def _prepare(features: torch.Tensor, normalize: bool) -> torch.Tensor:
    if features.ndim == 1:
        features = features.unsqueeze(0)
    features = features.float()
    return F.normalize(features, dim=-1) if normalize else features


class ClipEncoder:
    def __init__(
        self, model_name: str, device: torch.device, normalize: bool = True
    ) -> None:
        try:
            import clip
        except ImportError as error:
            raise ImportError("Install the project 'clip' extra to use CLIP") from error
        self.clip = clip
        self.device = device
        self.normalize = normalize
        self.model, self.preprocess = clip.load(model_name, device=device)
        self.model.eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        image = self.preprocess(Image.open(image_path).convert("RGB"))
        features = self.model.encode_image(image.unsqueeze(0).to(self.device))
        return _prepare(features, self.normalize)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.clip.tokenize(list(texts), truncate=True).to(self.device)
        return _prepare(self.model.encode_text(tokens), self.normalize)


class LongClipEncoder:
    """Adapter shared by SmartCLIP and LongCLIP local source trees."""

    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        source = str(source_root.resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
        try:
            longclip = importlib.import_module("model.longclip")
        except ImportError as error:
            raise ImportError(
                f"Could not import model.longclip from {source_root}"
            ) from error
        self.longclip = longclip
        self.device = device
        self.normalize = normalize
        self.model, self.preprocess = longclip.load(str(checkpoint), device=device)
        self.model.eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        image = self.preprocess(Image.open(image_path).convert("RGB"))
        features = self.model.encode_image(image.unsqueeze(0).to(self.device))
        return _prepare(features, self.normalize)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.longclip.tokenize(list(texts)).to(self.device)
        return _prepare(self.model.encode_text(tokens), self.normalize)


class OpenClipEncoder:
    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        try:
            import open_clip
        except ImportError as error:
            raise ImportError(
                "Install the project 'openclip' extra to use OpenCLIP or MetaCLIP"
            ) from error
        self.device = device
        self.normalize = normalize
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        image = self.preprocess(Image.open(image_path).convert("RGB"))
        features = self.model.encode_image(image.unsqueeze(0).to(self.device))
        return _prepare(features, self.normalize)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(list(texts)).to(self.device)
        return _prepare(self.model.encode_text(tokens), self.normalize)


class BgeVlEncoder:
    def __init__(
        self,
        model_name: str,
        processor_name: str,
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        try:
            from transformers import AutoModel
        except ImportError as error:
            raise ImportError("Install the project 'transformers' extra") from error
        self.normalize = normalize
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model.set_processor(processor_name)
        self.model = self.model.to(device).eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        return _prepare(
            self.model.encode(images=str(image_path)), self.normalize
        )

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        rows = [self.model.encode(text=text) for text in texts]
        features = torch.cat([row.reshape(1, -1) for row in rows], dim=0)
        return _prepare(features, self.normalize)


class VistaEncoder:
    def __init__(
        self,
        source_root: Path,
        model_name: str,
        model_weight: Path,
        device: torch.device,
        normalize: bool = True,
    ) -> None:
        source = str(source_root.resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
        try:
            from visual_bge.modeling import Visualized_BGE
        except ImportError as error:
            raise ImportError(
                f"Could not import visual_bge from {source_root}"
            ) from error
        self.normalize = normalize
        self.model = Visualized_BGE(
            model_name_bge=model_name,
            model_weight=str(model_weight),
        ).to(device)
        self.model.eval()

    @torch.inference_mode()
    def encode_image(self, image_path: Path) -> torch.Tensor:
        return _prepare(self.model.encode(image=str(image_path)), self.normalize)

    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        rows = [self.model.encode(text=text) for text in texts]
        features = torch.cat([row.reshape(1, -1) for row in rows], dim=0)
        return _prepare(features, self.normalize)


@dataclass(frozen=True)
class BaselineConfig:
    name: str
    device: torch.device
    model_name: str | None = None
    pretrained: str | None = None
    checkpoint: Path | None = None
    source_root: Path | None = None
    processor_name: str | None = None
    model_weight: Path | None = None
    normalize: bool = True


def _required(value, option: str, model: str):
    if value is None:
        raise ValueError(f"{option} is required for {model}")
    return value


def create_baseline_encoder(config: BaselineConfig):
    """Construct one encoder without importing dependencies for other models."""
    if config.name == "clip":
        return ClipEncoder(
            config.model_name or "ViT-L/14", config.device, config.normalize
        )
    if config.name in {"smartclip", "longclip"}:
        return LongClipEncoder(
            _required(config.source_root, "--source-root", config.name),
            _required(config.checkpoint, "--checkpoint", config.name),
            config.device,
            config.normalize,
        )
    if config.name == "metaclip":
        return OpenClipEncoder(
            config.model_name or "ViT-B-32",
            config.pretrained or "metaclip_400m",
            config.device,
            config.normalize,
        )
    if config.name == "openclip":
        return OpenClipEncoder(
            config.model_name or "ViT-L-14",
            config.pretrained or "laion2b_s32b_b82k",
            config.device,
            config.normalize,
        )
    if config.name == "bge-vl":
        model_name = config.model_name or "BAAI/BGE-VL-large"
        return BgeVlEncoder(
            model_name,
            config.processor_name or "BAAI/BGE-VL-large",
            config.device,
            config.normalize,
        )
    if config.name == "vista":
        return VistaEncoder(
            _required(config.source_root, "--source-root", config.name),
            config.model_name or "BAAI/bge-base-en-v1.5",
            _required(config.model_weight, "--model-weight", config.name),
            config.device,
            config.normalize,
        )
    raise ValueError(f"Unsupported baseline: {config.name}")
