"""Multimodal alignment feature construction. / 多模态对齐特征构建。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from PIL import Image
from tqdm import tqdm

from saita.data.object_detection import IMAGE_SUFFIXES
from saita.data.feature_encoders import FeatureEncoder
from saita.data.syntax_graph import build_syntax_graph


@dataclass(frozen=True)
class ImageCaptions:
    image_id: str
    captions: tuple[str, ...]


def load_annotations(path: Path) -> list[ImageCaptions]:
    """Load image captions from the mapping format used by the research code."""
    with path.open("r", encoding="utf-8") as handle:
        raw: Any = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("Annotation JSON must map image IDs to caption records")

    records = []
    for image_id, value in raw.items():
        captions = value.get("caption", value.get("captions")) if isinstance(value, dict) else value
        if isinstance(captions, str):
            captions = [captions]
        if not isinstance(captions, list) or not all(isinstance(x, str) for x in captions):
            raise ValueError(f"Invalid captions for image {image_id!r}")
        records.append(ImageCaptions(str(image_id), tuple(captions)))
    return records


def resolve_image(image_id: str, image_roots: Sequence[Path]) -> Path:
    """Resolve common direct, Flickr/VG, and COCO image naming schemes."""
    image_name = Path(image_id).name
    candidates = []
    for root in image_roots:
        candidates.append(root / image_name)
        if Path(image_name).suffix.lower() not in IMAGE_SUFFIXES:
            candidates.extend(root / f"{image_name}{suffix}" for suffix in sorted(IMAGE_SUFFIXES))
            try:
                numeric_id = int(image_id)
            except ValueError:
                continue
            candidates.extend(
                [
                    root / f"COCO_train2014_{numeric_id:012d}.jpg",
                    root / f"COCO_val2014_{numeric_id:012d}.jpg",
                ]
            )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not resolve image {image_id!r} under {image_roots}")


def object_directory_name(image_id: str, strategy: str) -> str:
    stem = Path(image_id).stem
    return stem.rsplit("_", maxsplit=1)[-1] if strategy == "coco" else stem


def iter_object_images(directory: Path) -> Iterable[Path]:
    if not directory.is_dir():
        return iter(())
    return (
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def build_alignment_samples(
    annotations: Sequence[ImageCaptions],
    image_roots: Sequence[Path],
    object_root: Path,
    encoder: FeatureEncoder,
    nlp,
    object_id_strategy: str = "stem",
    require_objects: bool = True,
    skip_errors: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build serializable Stage 1 samples while preserving training field names."""
    samples: list[dict[str, Any]] = []
    failed_images = 0
    skipped_without_objects = 0

    for record in tqdm(annotations, desc="Building Stage 1 features"):
        try:
            image_path = resolve_image(record.image_id, image_roots)
            with Image.open(image_path) as source:
                image_feature = encoder.encode_image(source.convert("RGB"))

            crop_dir = object_root / object_directory_name(
                record.image_id, object_id_strategy
            )
            object_features = []
            for crop_path in iter_object_images(crop_dir):
                with Image.open(crop_path) as crop:
                    object_features.append(encoder.encode_image(crop.convert("RGB")))

            if require_objects and not object_features:
                skipped_without_objects += 1
                continue

            for caption in record.captions:
                graph = build_syntax_graph(caption, nlp, encoder)
                samples.append(
                    {
                        "image_feature": image_feature,
                        "obj_feature": object_features,
                        "image_id": record.image_id,
                        "caption": caption,
                        "secondary_node": graph.secondary_node,
                        "embs_set": graph.embs_set,
                        "terminal_node": graph.terminal_node,
                        "caption_embed": graph.caption_embed,
                    }
                )
        except Exception:
            failed_images += 1
            if not skip_errors:
                raise

    stats = {
        "images": len(annotations),
        "samples": len(samples),
        "failed_images": failed_images,
        "skipped_without_objects": skipped_without_objects,
    }
    return samples, stats


def save_samples(samples: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(samples, output_path)
