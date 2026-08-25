"""Alignment datasets and collation. / 对齐训练数据集与批处理。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
from torch.utils.data import Dataset

DatasetMode = Literal["global", "graph"]


def as_feature_vector(value: torch.Tensor, field: str) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"{field} must be a torch.Tensor")
    value = value.squeeze(0).float()
    if value.ndim != 1:
        raise ValueError(f"{field} must contain one feature vector, got {value.shape}")
    return value


class AlignmentFeatureDataset(Dataset):
    """Load one or more Stage 1 feature shards."""

    GLOBAL_FIELDS = {"image_feature", "caption_embed"}
    GRAPH_FIELDS = GLOBAL_FIELDS | {
        "obj_feature",
        "secondary_node",
        "embs_set",
        "terminal_node",
    }

    def __init__(self, paths: Sequence[Path], mode: DatasetMode) -> None:
        if not paths:
            raise ValueError("At least one Stage 1 feature shard is required")
        self.mode = mode
        self.samples: list[dict[str, Any]] = []
        required = self.GLOBAL_FIELDS if mode == "global" else self.GRAPH_FIELDS

        for path in paths:
            shard = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(shard, list):
                raise ValueError(f"Expected a list of samples in {path}")
            for index, sample in enumerate(shard):
                if not isinstance(sample, dict):
                    raise ValueError(f"Sample {index} in {path} is not a dictionary")
                missing = required.difference(sample)
                if missing:
                    raise ValueError(
                        f"Sample {index} in {path} is missing fields: {sorted(missing)}"
                    )
            self.samples.extend(shard)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if self.mode == "global":
            return (
                as_feature_vector(sample["image_feature"], "image_feature"),
                as_feature_vector(sample["caption_embed"], "caption_embed"),
            )
        return sample


@dataclass(frozen=True)
class AlignmentBatch:
    graphs: list[dict[int, dict[str, list[Any]]]]
    node_features: list[dict[int, torch.Tensor]]
    root_nodes: list[set[int]]
    caption_features: list[torch.Tensor]
    image_features: list[torch.Tensor]
    object_features: list[list[torch.Tensor]]

    def to(self, device: torch.device) -> "AlignmentBatch":
        return AlignmentBatch(
            graphs=self.graphs,
            node_features=[
                {
                    node_id: as_feature_vector(value, "embs_set").to(
                        device, non_blocking=True
                    )
                    for node_id, value in features.items()
                }
                for features in self.node_features
            ],
            root_nodes=self.root_nodes,
            caption_features=[
                as_feature_vector(value, "caption_embed").to(
                    device, non_blocking=True
                )
                for value in self.caption_features
            ],
            image_features=[
                as_feature_vector(value, "image_feature").to(
                    device, non_blocking=True
                )
                for value in self.image_features
            ],
            object_features=[
                [
                    as_feature_vector(value, "obj_feature").to(
                        device, non_blocking=True
                    )
                    for value in objects
                ]
                for objects in self.object_features
            ],
        )


def collate_alignment_batch(samples: list[dict[str, Any]]) -> AlignmentBatch:
    return AlignmentBatch(
        graphs=[sample["secondary_node"] for sample in samples],
        node_features=[sample["embs_set"] for sample in samples],
        root_nodes=[set(sample["terminal_node"]) for sample in samples],
        caption_features=[sample["caption_embed"] for sample in samples],
        image_features=[sample["image_feature"] for sample in samples],
        object_features=[sample["obj_feature"] for sample in samples],
    )
