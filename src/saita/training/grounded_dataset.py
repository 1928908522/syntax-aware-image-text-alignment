"""Merge base features with grounded syntax graphs. / 合并基础特征与视觉增强句法图。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset


def sample_key(sample: dict[str, Any]) -> tuple[str, str]:
    return str(sample["image_id"]), str(sample["caption"])


def _load_shards(paths: Sequence[Path]) -> list[dict[str, Any]]:
    samples = []
    for path in paths:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(shard, list):
            raise ValueError(f"Expected a list of samples in {path}")
        samples.extend(shard)
    return samples


class GroundedFeatureDataset(Dataset):
    """Apply replacement graphs to complete Stage 1 feature samples."""

    GRAPH_FIELDS = {"secondary_node", "embs_set", "terminal_node"}
    BASE_FIELDS = GRAPH_FIELDS | {
        "image_id",
        "caption",
        "image_feature",
        "caption_embed",
        "obj_feature",
    }

    def __init__(
        self,
        base_paths: Sequence[Path],
        replacement_paths: Sequence[Path],
        require_replacement: bool = False,
    ) -> None:
        if not base_paths or not replacement_paths:
            raise ValueError("Base and replacement feature shards are required")
        self.base_samples = _load_shards(base_paths)
        replacements = _load_shards(replacement_paths)
        self.replacements: dict[tuple[str, str], dict[str, Any]] = {}

        for index, replacement in enumerate(replacements):
            missing = {"image_id", "caption"} | self.GRAPH_FIELDS
            missing = missing.difference(replacement)
            if missing:
                raise ValueError(
                    f"Replacement {index} is missing fields: {sorted(missing)}"
                )
            key = sample_key(replacement)
            if key in self.replacements:
                raise ValueError(f"Duplicate Stage 2 replacement key: {key}")
            self.replacements[key] = replacement

        self.matched_samples = 0
        for index, sample in enumerate(self.base_samples):
            missing = self.BASE_FIELDS.difference(sample)
            if missing:
                raise ValueError(
                    f"Base sample {index} is missing fields: {sorted(missing)}"
                )
            if sample_key(sample) in self.replacements:
                self.matched_samples += 1
            elif require_replacement:
                raise ValueError(
                    f"No Stage 2 replacement for base sample {sample_key(sample)}"
                )

    def __len__(self) -> int:
        return len(self.base_samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.base_samples[index]
        replacement = self.replacements.get(sample_key(sample))
        if replacement is None:
            return sample
        merged = dict(sample)
        for field in self.GRAPH_FIELDS:
            merged[field] = replacement[field]
        return merged
