"""Numerical analysis shared by the experiment figures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

DEFAULT_NEGATIVE_KEYS = (
    "text_feature_build1",
    "text_feature_build2",
    "text_feature_build3",
    "text_feature_build4",
    "text_feature_neutral",
)

DEFAULT_PERTURBATION_NAMES = ("LR", "NF", "PA", "TS", "FP")


@dataclass(frozen=True)
class PerturbationTriplets:
    image: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    perturbation: np.ndarray


@dataclass(frozen=True)
class MarginStatistics:
    margins: np.ndarray
    accuracy: float
    mean: float


@dataclass(frozen=True)
class DistributionOverlap:
    value: float
    positive_histogram: np.ndarray
    negative_histogram: np.ndarray
    bin_edges: np.ndarray


@dataclass(frozen=True)
class SimilaritySamples:
    positive: np.ndarray
    negative: np.ndarray

def load_feature_shard(path: Path) -> list[dict[str, Any]]:
    records = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"Expected a list of feature records in {path}")
    return records


def as_vector(value: Any, field: str) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().float().cpu().numpy()
    vector = np.asarray(value, dtype=np.float32).squeeze()
    if vector.ndim != 1:
        raise ValueError(f"{field} must contain one feature vector, got {vector.shape}")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"{field} contains an invalid zero or non-finite vector")
    return vector / norm


def collect_perturbation_triplets(
    records: Sequence[dict[str, Any]],
    negative_keys: Sequence[str] = DEFAULT_NEGATIVE_KEYS,
) -> PerturbationTriplets:
    """Collect every image-positive-perturbation tuple in stable order."""
    images: list[np.ndarray] = []
    positives: list[np.ndarray] = []
    negatives: list[np.ndarray] = []
    perturbations: list[int] = []

    for record_index, record in enumerate(records):
        image = as_vector(record["image_feature"], "image_feature")
        positive_features = record.get("text_feature", [])
        for key in negative_keys:
            if key not in record:
                raise ValueError(f"Missing {key} in feature record {record_index}")
            if len(record[key]) != len(positive_features):
                raise ValueError(
                    f"{key} and text_feature lengths differ in record {record_index}"
                )
        for caption_index, positive_value in enumerate(positive_features):
            positive = as_vector(positive_value, "text_feature")
            for perturbation_index, key in enumerate(negative_keys):
                negative = as_vector(record[key][caption_index], key)
                if image.shape != positive.shape or image.shape != negative.shape:
                    raise ValueError(
                        f"Feature dimensions differ in record {record_index}"
                    )
                images.append(image)
                positives.append(positive)
                negatives.append(negative)
                perturbations.append(perturbation_index)

    if not images:
        raise ValueError("No perturbation triplets were found")
    return PerturbationTriplets(
        image=np.stack(images),
        positive=np.stack(positives),
        negative=np.stack(negatives),
        perturbation=np.asarray(perturbations, dtype=np.int64),
    )


def compute_margin_statistics(triplets: PerturbationTriplets) -> MarginStatistics:
    positive_similarity = np.einsum("ij,ij->i", triplets.image, triplets.positive)
    negative_similarity = np.einsum("ij,ij->i", triplets.image, triplets.negative)
    margins = positive_similarity - negative_similarity
    return MarginStatistics(
        margins=margins,
        accuracy=float(np.mean(margins > 0)),
        mean=float(np.mean(margins)),
    )


def collect_kde_similarity_samples(
    records: Sequence[dict[str, Any]],
    max_negative_samples: int = 30_000,
    seed: int = 42,
    negative_keys: Sequence[str] = DEFAULT_NEGATIVE_KEYS,
) -> SimilaritySamples:
    """Collect positive scores and a bounded sample of global/local negatives."""
    if max_negative_samples <= 0:
        raise ValueError("max_negative_samples must be positive")

    images: list[np.ndarray] = []
    positives: list[np.ndarray] = []
    local_negatives: list[np.ndarray] = []
    sample_ids: list[int] = []
    sample_sizes: list[int] = []

    for record_index, record in enumerate(records):
        image = as_vector(record["image_feature"], "image_feature")
        positive_features = record.get("text_feature", [])
        sample_sizes.append(len(positive_features))
        for key in negative_keys:
            if key not in record or len(record[key]) != len(positive_features):
                raise ValueError(
                    f"{key} and text_feature lengths differ in record {record_index}"
                )
        for caption_index, positive_value in enumerate(positive_features):
            positive = as_vector(positive_value, "text_feature")
            negatives = np.stack(
                [as_vector(record[key][caption_index], key) for key in negative_keys]
            )
            if image.shape != positive.shape or negatives.shape[1] != image.shape[0]:
                raise ValueError(f"Feature dimensions differ in record {record_index}")
            images.append(image)
            positives.append(positive)
            local_negatives.append(negatives)
            sample_ids.append(record_index)

    if not images:
        raise ValueError("No positive text features were found")

    image_matrix = np.stack(images)
    positive_matrix = np.stack(positives)
    local_matrix = np.stack(local_negatives)
    sample_ids_array = np.asarray(sample_ids, dtype=np.int64)
    positive_scores = np.einsum("ij,ij->i", image_matrix, positive_matrix)

    sizes = np.asarray(sample_sizes, dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(sizes[:-1])))
    global_counts = len(positive_matrix) - sizes[sample_ids_array]
    global_offsets = np.concatenate(([0], np.cumsum(global_counts)))
    global_total = int(global_offsets[-1])
    local_count = local_matrix.shape[1]
    local_total = len(image_matrix) * local_count
    total_negative_count = global_total + local_total

    rng = np.random.default_rng(seed)
    selected = rng.choice(
        total_negative_count,
        size=min(max_negative_samples, total_negative_count),
        replace=False,
    )
    negative_scores = np.empty(len(selected), dtype=np.float32)
    global_mask = selected < global_total

    global_selected = selected[global_mask]
    if global_selected.size:
        query = np.searchsorted(global_offsets[1:], global_selected, side="right")
        within_query = global_selected - global_offsets[query]
        query_sample = sample_ids_array[query]
        block_start = starts[query_sample]
        block_size = sizes[query_sample]
        candidate = within_query + (within_query >= block_start) * block_size
        negative_scores[global_mask] = np.einsum(
            "ij,ij->i", image_matrix[query], positive_matrix[candidate]
        )

    local_selected = selected[~global_mask] - global_total
    if local_selected.size:
        query = local_selected // local_count
        perturbation = local_selected % local_count
        negative_scores[~global_mask] = np.einsum(
            "ij,ij->i", image_matrix[query], local_matrix[query, perturbation]
        )

    return SimilaritySamples(
        positive=np.clip(positive_scores, -1.0, 1.0),
        negative=np.clip(negative_scores, -1.0, 1.0),
    )

def collect_similarity_by_type(
    triplets: PerturbationTriplets,
    perturbation_count: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    positive = np.einsum("ij,ij->i", triplets.image, triplets.positive)
    negative = np.einsum("ij,ij->i", triplets.image, triplets.negative)
    positive_once = positive[triplets.perturbation == 0]
    negatives = [
        negative[triplets.perturbation == index]
        for index in range(perturbation_count)
    ]
    return positive_once, negatives


def compute_distribution_overlap(
    positive: np.ndarray,
    negative: np.ndarray,
    bin_edges: np.ndarray,
) -> DistributionOverlap:
    if positive.size == 0 or negative.size == 0:
        raise ValueError("Positive and negative similarity arrays must be non-empty")
    positive_histogram, _ = np.histogram(positive, bins=bin_edges, density=True)
    negative_histogram, _ = np.histogram(negative, bins=bin_edges, density=True)
    overlap = np.minimum(positive_histogram, negative_histogram)
    value = float(np.sum(overlap * np.diff(bin_edges)))
    return DistributionOverlap(
        value=value,
        positive_histogram=positive_histogram,
        negative_histogram=negative_histogram,
        bin_edges=bin_edges,
    )


def shared_bin_edges(arrays: Sequence[np.ndarray], bins: int) -> np.ndarray:
    if bins <= 0:
        raise ValueError("bins must be positive")
    values = np.concatenate([array for array in arrays if array.size])
    lower = float(values.min())
    upper = float(values.max())
    if lower == upper:
        lower -= 0.5
        upper += 0.5
    return np.linspace(lower, upper, bins + 1)


def collect_primary_embeddings(
    records: Sequence[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    images = []
    texts = []
    for index, record in enumerate(records):
        positive_features = record.get("text_feature", [])
        if not positive_features:
            raise ValueError(f"No positive text feature in record {index}")
        image = as_vector(record["image_feature"], "image_feature")
        text = as_vector(positive_features[0], "text_feature")
        if image.shape != text.shape:
            raise ValueError(f"Feature dimensions differ in record {index}")
        images.append(image)
        texts.append(text)
    if len(images) < 2:
        raise ValueError("At least two records are required for triplet distances")
    return np.stack(images), np.stack(texts)


def sample_triplet_distances(
    baseline_records: Sequence[dict[str, Any]],
    method_records: Sequence[dict[str, Any]],
    sample_count: int,
    seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Use identical anchor and random-negative indices for both models."""
    baseline_image, baseline_text = collect_primary_embeddings(baseline_records)
    method_image, method_text = collect_primary_embeddings(method_records)
    count = min(len(baseline_image), len(method_image))
    if count < 2:
        raise ValueError("At least two aligned records are required")
    sample_count = min(sample_count, count)
    rng = np.random.default_rng(seed)
    anchor_indices = rng.choice(count, size=sample_count, replace=False)
    offsets = rng.integers(1, count, size=sample_count)
    negative_indices = (anchor_indices + offsets) % count

    def distances(image: np.ndarray, text: np.ndarray):
        positive_similarity = np.einsum(
            "ij,ij->i", image[anchor_indices], text[anchor_indices]
        )
        negative_similarity = np.einsum(
            "ij,ij->i", image[anchor_indices], text[negative_indices]
        )
        return 1 - positive_similarity, 1 - negative_similarity

    return {
        "baseline": distances(baseline_image, baseline_text),
        "method": distances(method_image, method_text),
    }
