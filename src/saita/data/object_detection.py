"""Object detection and crop extraction. / 目标检测与区域裁剪。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal

import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.transforms.functional import pil_to_tensor
from tqdm import tqdm

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ImageIdStrategy = Literal["stem", "coco"]


def iter_images(image_dir: Path, recursive: bool = False) -> Iterable[Path]:
    """Yield supported image files in a deterministic order."""
    iterator = image_dir.rglob("*") if recursive else image_dir.iterdir()
    return (
        path
        for path in sorted(iterator)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def image_id_from_path(path: Path, strategy: ImageIdStrategy = "stem") -> str:
    """Return the directory key used to store an image's object crops."""
    if strategy == "coco":
        return path.stem.rsplit("_", maxsplit=1)[-1]
    return path.stem


def load_detector(checkpoint: Path | None, device: torch.device) -> torch.nn.Module:
    """Load Faster R-CNN from a local checkpoint or torchvision weights."""
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    if checkpoint is None:
        model = fasterrcnn_resnet50_fpn(weights=weights)
    else:
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)

    return model.to(device).eval()


@torch.inference_mode()
def detect_objects(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    confidence_threshold: float,
) -> list[tuple[list[float], int, float]]:
    """Detect objects and return box, class index, and confidence triples."""
    tensor = pil_to_tensor(image).float().div(255).to(device)
    prediction = model([tensor])[0]

    detections = []
    for box, label, score in zip(
        prediction["boxes"], prediction["labels"], prediction["scores"]
    ):
        confidence = float(score.item())
        if confidence < confidence_threshold:
            continue
        detections.append((box.detach().cpu().tolist(), int(label.item()), confidence))
    return detections


def crop_objects(
    image_paths: Iterable[Path],
    output_dir: Path,
    model: torch.nn.Module,
    device: torch.device,
    confidence_threshold: float = 0.5,
    min_area: int = 32 * 32,
    id_strategy: ImageIdStrategy = "stem",
    overwrite: bool = False,
) -> dict[str, int]:
    """Detect and save object crops, grouped by source image ID."""
    categories = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]
    image_paths = list(image_paths)
    saved_crops = 0
    skipped_images = 0

    for image_path in tqdm(image_paths, desc="Cropping detected objects"):
        object_dir = output_dir / image_id_from_path(image_path, id_strategy)
        if object_dir.exists() and any(object_dir.iterdir()) and not overwrite:
            skipped_images += 1
            continue
        object_dir.mkdir(parents=True, exist_ok=True)

        with Image.open(image_path) as source:
            image = source.convert("RGB")
        detections = detect_objects(model, image, device, confidence_threshold)
        class_counts: defaultdict[str, int] = defaultdict(int)

        for box, label, _score in detections:
            left, top, right, bottom = box
            if (right - left) * (bottom - top) <= min_area:
                continue

            category = categories[label] if label < len(categories) else f"class_{label}"
            safe_category = category.replace(" ", "_").replace("/", "_")
            index = class_counts[safe_category]
            class_counts[safe_category] += 1
            crop_path = object_dir / f"{safe_category}_{index:03d}.png"
            image.crop((left, top, right, bottom)).save(crop_path)
            saved_crops += 1

    return {
        "images": len(image_paths),
        "skipped_images": skipped_images,
        "saved_crops": saved_crops,
    }
