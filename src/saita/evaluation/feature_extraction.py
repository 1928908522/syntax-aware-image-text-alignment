"""Shared data contract for offline image-text evaluation features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import torch
from tqdm import tqdm


@dataclass(frozen=True)
class EvaluationSample:
    image_id: str
    captions: tuple[str, ...]
    negative_captions: tuple[str, ...]


class FeatureEncoder(Protocol):
    def encode_image(self, image_path: Path) -> torch.Tensor: ...

    def encode_text(self, texts: Sequence[str]) -> torch.Tensor: ...


def _as_text_tuple(value: Any, field: str, image_id: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} for {image_id} must be a string list")
    return tuple(value)


def load_evaluation_samples(
    annotations_path: Path, limit: int | None = None
) -> list[EvaluationSample]:
    """Load the common Flickr30k, Visual Genome, and CC3M JSON format."""
    with annotations_path.open("r", encoding="utf-8") as file:
        annotations = json.load(file)
    if not isinstance(annotations, dict):
        raise ValueError("Evaluation annotations must be a JSON object")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")

    samples: list[EvaluationSample] = []
    for image_id, value in annotations.items():
        if limit is not None and len(samples) >= limit:
            break
        if not isinstance(value, dict) or "caption" not in value:
            raise ValueError(f"Invalid annotation for {image_id}")
        captions = _as_text_tuple(value["caption"], "caption", image_id)
        negatives = _as_text_tuple(
            value.get("caption_false", []), "caption_false", image_id
        )
        if not captions:
            raise ValueError(f"At least one caption is required for {image_id}")
        samples.append(EvaluationSample(image_id, captions, negatives))
    return samples


def _feature_rows(features: torch.Tensor, count: int, field: str) -> list[torch.Tensor]:
    if not torch.is_tensor(features):
        raise TypeError(f"{field} encoder output must be a torch.Tensor")
    features = features.detach().float().cpu()
    if features.ndim == 1:
        features = features.unsqueeze(0)
    if features.ndim != 2 or features.shape[0] != count:
        raise ValueError(
            f"{field} encoder returned {tuple(features.shape)} for {count} inputs"
        )
    return [row.contiguous() for row in features]


def extract_features(
    samples: Sequence[EvaluationSample],
    image_root: Path,
    output_path: Path,
    encoder: FeatureEncoder,
) -> list[dict[str, Any]]:
    """Encode all samples once and save a model-independent feature shard."""
    records: list[dict[str, Any]] = []
    for sample in tqdm(samples, desc="Extracting evaluation features"):
        image_path = image_root / sample.image_id
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        image_rows = _feature_rows(encoder.encode_image(image_path), 1, "image")
        positive_rows = _feature_rows(
            encoder.encode_text(sample.captions), len(sample.captions), "text"
        )
        if sample.negative_captions:
            negative_rows = _feature_rows(
                encoder.encode_text(sample.negative_captions),
                len(sample.negative_captions),
                "negative text",
            )
        else:
            negative_rows = []
        records.append(
            {
                "image_id": sample.image_id,
                "caption": list(sample.captions),
                "caption_false": list(sample.negative_captions),
                "image_feature": image_rows[0],
                "text_feature": positive_rows,
                "text_feature_false": negative_rows,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(records, temporary_path)
    temporary_path.replace(output_path)
    return records


def _load_feature_list(path: Path) -> list[dict[str, Any]]:
    records = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"Expected a list of feature records in {path}")
    return records


def merge_feature_sets(
    feature_paths: Mapping[str, Path], output_path: Path
) -> list[dict[str, Any]]:
    """Merge separately encoded perturbation types into one feature shard."""
    if not feature_paths:
        raise ValueError("At least one labeled feature path is required")
    if any(not label or label.startswith("text_feature") for label in feature_paths):
        raise ValueError("Feature labels must be non-empty short names")

    loaded = {label: _load_feature_list(path) for label, path in feature_paths.items()}
    lengths = {label: len(records) for label, records in loaded.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Feature shards have different lengths: {lengths}")

    first_label = next(iter(loaded))
    merged: list[dict[str, Any]] = []
    for index, reference in enumerate(loaded[first_label]):
        record = {
            key: reference[key]
            for key in ("image_id", "caption", "caption_false")
            if key in reference
        }
        record["image_feature"] = reference["image_feature"]
        record["text_feature"] = reference["text_feature"]
        reference_id = reference.get("image_id")
        for label, records in loaded.items():
            candidate = records[index]
            if (
                reference_id is not None
                and candidate.get("image_id") is not None
                and candidate["image_id"] != reference_id
            ):
                raise ValueError(
                    f"Image mismatch at index {index}: "
                    f"{reference_id!r} != {candidate['image_id']!r}"
                )
            if "text_feature_false" not in candidate:
                raise ValueError(f"Missing text_feature_false in {feature_paths[label]}")
            record[f"text_feature_{label}"] = candidate["text_feature_false"]
        merged.append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, output_path)
    return merged
