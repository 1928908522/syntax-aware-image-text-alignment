"""Visual grounding inference helpers. / 视觉定位推理工具。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from saita.visual_grounding.rccf import RCCF


@torch.inference_mode()
def predict_mask(
    model: RCCF,
    image: Image.Image,
    token_embeddings: Sequence[torch.Tensor] | torch.Tensor,
    device: torch.device,
    image_size: int = 224,
) -> torch.Tensor:
    """Return a probability mask with shape [image_size, image_size]."""
    resized = image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    image_tensor = pil_to_tensor(resized).float().div(255).unsqueeze(0).to(device)
    if torch.is_tensor(token_embeddings):
        embeddings = token_embeddings
    else:
        embeddings = torch.stack(list(token_embeddings))
    if embeddings.ndim == 2:
        embeddings = embeddings.unsqueeze(0)
    if embeddings.ndim != 3 or embeddings.shape[0] != 1:
        raise ValueError("token_embeddings must have shape [tokens, dim] or [1, tokens, dim]")
    embeddings = embeddings.float().to(device)
    lengths = torch.tensor([embeddings.shape[1]], device=device)
    return torch.sigmoid(model(image_tensor, embeddings, lengths)[0]).cpu()


def apply_grounding_mask(
    image: Image.Image, mask: torch.Tensor, image_size: int = 224
) -> Image.Image:
    """Multiply a resized RGB image by a grounding probability mask."""
    resized = image.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    pixels = np.asarray(resized, dtype=np.float32)
    mask_values = mask.detach().float().cpu().numpy()[..., None]
    result = np.clip(pixels * mask_values, 0, 255).astype(np.uint8)
    return Image.fromarray(result)
