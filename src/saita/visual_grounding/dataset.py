"""Referring-expression data preparation and loading."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

from saita.data.alignment_features import resolve_image


class TextEncoder(Protocol):
    def encode_text(self, text: str) -> torch.Tensor: ...


def _feature_vector(value: torch.Tensor) -> torch.Tensor:
    value = value.detach().cpu().squeeze(0).float()
    if value.ndim != 1:
        raise ValueError(f"Expected one text feature vector, got {value.shape}")
    return value


def _caption_tokens(value: Any) -> list[str]:
    if isinstance(value, str):
        tokens = value.split()
    elif isinstance(value, (list, tuple)) and all(
        isinstance(token, str) for token in value
    ):
        tokens = list(value)
    else:
        raise ValueError(f"Unsupported referring expression: {value!r}")
    if not tokens:
        raise ValueError("Referring expressions cannot be empty")
    return tokens


def bbox_to_mask(
    box: Sequence[float],
    original_size: tuple[int, int],
    output_size: int = 224,
) -> torch.Tensor:
    """Convert an absolute COCO-format [x, y, width, height] box to a mask."""
    if len(box) != 4:
        raise ValueError(f"Expected a four-value bounding box, got {box}")
    original_width, original_height = original_size
    x, y, width, height = (float(value) for value in box)
    x_min = max(0, min(output_size, round(x * output_size / original_width)))
    x_max = max(
        x_min, min(output_size, round((x + width) * output_size / original_width))
    )
    y_min = max(0, min(output_size, round(y * output_size / original_height)))
    y_max = max(
        y_min, min(output_size, round((y + height) * output_size / original_height))
    )
    mask = torch.zeros(output_size, output_size, dtype=torch.float32)
    mask[y_min:y_max, x_min:x_max] = 1.0
    return mask


def prepare_grounding_samples(
    annotation_path: Path,
    image_roots: Sequence[Path],
    text_encoder: TextEncoder,
    start: int = 0,
    end: int | None = None,
    image_size: int = 224,
    skip_errors: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Create RCCF training samples from RefCOCO-style pickle annotations."""
    with annotation_path.open("rb") as handle:
        records = pickle.load(handle)
    if not isinstance(records, list):
        raise ValueError("Referring-expression annotations must be a list")
    selected = records[start:end]
    samples = []
    failures = 0

    for record in tqdm(selected, desc="Preparing visual grounding data"):
        try:
            image_path = resolve_image(str(record["image_id"]), image_roots)
            with Image.open(image_path) as source:
                original_size = source.size
            tokens = _caption_tokens(record["caption"])
            embeddings = torch.stack(
                [_feature_vector(text_encoder.encode_text(token)) for token in tokens]
            )
            samples.append(
                {
                    "image": str(image_path),
                    "true_map": bbox_to_mask(
                        record["box"], original_size, image_size
                    ),
                    "caption_emb": embeddings,
                    "token_num": len(tokens),
                    "tokens": tokens,
                    "image_id": str(record["image_id"]),
                }
            )
        except Exception:
            failures += 1
            if not skip_errors:
                raise

    return samples, {
        "annotations": len(selected),
        "samples": len(samples),
        "failures": failures,
    }


def save_grounding_samples(
    samples: list[dict[str, Any]], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)


class GroundingDataset(Dataset):
    """Lazily load images from one or more prepared grounding shards."""

    REQUIRED_FIELDS = {"image", "true_map", "caption_emb", "token_num"}

    def __init__(self, paths: Sequence[Path], image_size: int = 224) -> None:
        if not paths:
            raise ValueError("At least one visual grounding shard is required")
        self.image_size = image_size
        self.samples: list[dict[str, Any]] = []
        for path in paths:
            shard = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(shard, list):
                raise ValueError(f"Expected a list of samples in {path}")
            for index, sample in enumerate(shard):
                missing = self.REQUIRED_FIELDS.difference(sample)
                if missing:
                    raise ValueError(
                        f"Sample {index} in {path} is missing fields: {sorted(missing)}"
                    )
            self.samples.extend(shard)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample["image"]) as source:
            image = source.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
        image_tensor = pil_to_tensor(image).float().div(255)
        target = sample["true_map"].float()
        if target.shape != (self.image_size, self.image_size):
            target = torch.nn.functional.interpolate(
                target[None, None],
                size=(self.image_size, self.image_size),
                mode="nearest",
            )[0, 0]
        return image_tensor, target, sample["caption_emb"].float(), int(
            sample["token_num"]
        )


@dataclass(frozen=True)
class GroundingBatch:
    images: torch.Tensor
    targets: torch.Tensor
    caption_embeddings: torch.Tensor
    token_lengths: torch.Tensor

    def to(self, device: torch.device) -> "GroundingBatch":
        return GroundingBatch(
            images=self.images.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            caption_embeddings=self.caption_embeddings.to(
                device, non_blocking=True
            ),
            token_lengths=self.token_lengths.to(device, non_blocking=True),
        )


def collate_grounding(samples) -> GroundingBatch:
    images, targets, embeddings, lengths = zip(*samples)
    return GroundingBatch(
        images=torch.stack(images),
        targets=torch.stack(targets),
        caption_embeddings=pad_sequence(embeddings, batch_first=True),
        token_lengths=torch.tensor(lengths, dtype=torch.long),
    )
