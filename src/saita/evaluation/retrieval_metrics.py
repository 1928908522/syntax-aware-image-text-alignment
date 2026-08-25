"""Retrieval metrics for standard and perturbation-augmented evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from saita.evaluation.feature_analysis import DEFAULT_NEGATIVE_KEYS, as_vector


@dataclass(frozen=True)
class RetrievalFeatures:
    images: np.ndarray
    positive_texts: np.ndarray
    owners: np.ndarray
    perturbations: dict[str, np.ndarray]


@dataclass(frozen=True)
class RetrievalReport:
    protocol: str
    query_count: int
    recall: dict[int, float]
    mean_reciprocal_rank: float
    median_rank: float
    ndcg: dict[int, float]
    hard_negative_accuracy: float
    mean_margin: float

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "protocol": self.protocol,
            "query_count": self.query_count,
            "MRR": self.mean_reciprocal_rank,
            "MedR": self.median_rank,
            "HN-Acc": self.hard_negative_accuracy,
            "Margin": self.mean_margin,
        }
        result.update({f"R@{k}": value for k, value in self.recall.items()})
        result.update({f"NDCG@{k}": value for k, value in self.ndcg.items()})
        return result


def prepare_retrieval_features(
    records: Sequence[dict[str, Any]],
    negative_keys: Sequence[str] = DEFAULT_NEGATIVE_KEYS,
) -> RetrievalFeatures:
    if not records:
        raise ValueError("At least one feature record is required")
    images = []
    positives = []
    owners = []
    perturbations = {key: [] for key in negative_keys}
    feature_dimension = None

    for owner, record in enumerate(records):
        image = as_vector(record["image_feature"], "image_feature")
        if feature_dimension is None:
            feature_dimension = len(image)
        if len(image) != feature_dimension:
            raise ValueError(f"Image feature dimension differs in record {owner}")
        images.append(image)
        positive_values = record.get("text_feature", [])
        if not positive_values:
            raise ValueError(f"No positive text features in record {owner}")
        for key in negative_keys:
            if key not in record:
                continue
            if len(record[key]) != len(positive_values):
                raise ValueError(f"{key} length differs in record {owner}")
        for caption_index, value in enumerate(positive_values):
            positive = as_vector(value, "text_feature")
            if len(positive) != feature_dimension:
                raise ValueError(f"Text feature dimension differs in record {owner}")
            positives.append(positive)
            owners.append(owner)
            for key in negative_keys:
                if key in record:
                    perturbation = as_vector(record[key][caption_index], key)
                    if len(perturbation) != feature_dimension:
                        raise ValueError(
                            f"Perturbation feature dimension differs in record {owner}"
                        )
                    perturbations[key].append(perturbation)

    available_perturbations = {
        key: np.stack(values)
        for key, values in perturbations.items()
        if values
    }
    return RetrievalFeatures(
        images=np.stack(images),
        positive_texts=np.stack(positives),
        owners=np.asarray(owners, dtype=np.int64),
        perturbations=available_perturbations,
    )


def _standard_recall(
    features: RetrievalFeatures, ks: Sequence[int]
) -> dict[int, float]:
    similarities = features.images @ features.positive_texts.T
    hits = {k: 0 for k in ks}
    for image_index, scores in enumerate(similarities):
        order = np.argsort(-scores, kind="stable")
        relevance = features.owners[order] == image_index
        for k in ks:
            hits[k] += int(np.any(relevance[: min(k, len(relevance))]))
    return {k: hits[k] / len(features.images) for k in ks}


def _fine_grained_ranks(
    features: RetrievalFeatures,
    include_perturbations: bool,
    negative_keys: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    ranks = []
    margins = []
    for target_index, owner in enumerate(features.owners):
        image = features.images[owner]
        positive_score = float(image @ features.positive_texts[target_index])
        cross_image_mask = features.owners != owner
        negative_scores = image @ features.positive_texts[cross_image_mask].T
        score_parts = [negative_scores]
        if include_perturbations:
            missing = [key for key in negative_keys if key not in features.perturbations]
            if missing:
                raise ValueError(
                    f"Perturbed protocol is missing feature keys: {missing}"
                )
            score_parts.append(
                np.asarray(
                    [
                        image @ features.perturbations[key][target_index]
                        for key in negative_keys
                    ],
                    dtype=np.float32,
                )
            )
        available_parts = [part for part in score_parts if part.size]
        if not available_parts:
            raise ValueError("Each query requires at least one negative candidate")
        all_negative_scores = np.concatenate(available_parts)
        ranks.append(1 + int(np.sum(all_negative_scores > positive_score)))
        margins.append(positive_score - float(all_negative_scores.max()))
    return np.asarray(ranks, dtype=np.int64), np.asarray(margins, dtype=np.float64)


def _ranking_metrics(
    ranks: np.ndarray, ks: Sequence[int]
) -> tuple[dict[int, float], float, float, dict[int, float], float]:
    recall = {k: float(np.mean(ranks <= k)) for k in ks}
    reciprocal_rank = 1.0 / ranks
    ndcg = {
        k: float(
            np.mean(
                np.where(ranks <= k, 1.0 / np.log2(ranks.astype(float) + 1.0), 0.0)
            )
        )
        for k in ks
    }
    return (
        recall,
        float(reciprocal_rank.mean()),
        float(np.median(ranks)),
        ndcg,
        float(np.mean(ranks == 1)),
    )


def evaluate_retrieval(
    records: Sequence[dict[str, Any]],
    protocol: str,
    ks: Sequence[int] = (1, 5, 10),
    negative_keys: Sequence[str] = DEFAULT_NEGATIVE_KEYS,
) -> RetrievalReport:
    """Combine the metrics formerly split across six legacy functions.

    The standard protocol uses canonical multi-positive R@K and caption-level
    ranks for MRR, MedR, NDCG, and HN-Acc. The perturbed protocol evaluates each
    caption against its aligned perturbations and all cross-image positives.
    """
    if protocol not in {"standard", "perturbed"}:
        raise ValueError("protocol must be 'standard' or 'perturbed'")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("ks must contain positive integers")
    features = prepare_retrieval_features(records, negative_keys)
    ranks, margins = _fine_grained_ranks(
        features, protocol == "perturbed", negative_keys
    )
    fine_recall, mrr, medr, ndcg, hn_accuracy = _ranking_metrics(ranks, ks)
    recall = _standard_recall(features, ks) if protocol == "standard" else fine_recall
    return RetrievalReport(
        protocol=protocol,
        query_count=len(ranks),
        recall=recall,
        mean_reciprocal_rank=mrr,
        median_rank=medr,
        ndcg=ndcg,
        hard_negative_accuracy=hn_accuracy,
        mean_margin=float(margins.mean()),
    )
