"""Dataset-level syntax, semantic, and optional NLI statistics."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PairSimilarity:
    tree_edit_distance: float
    dependency_jaccard: float
    semantic_similarity: float
    positive_word_count: int
    nli_label: str | None = None


@dataclass(frozen=True)
class DatasetSimilarityReport:
    pair_count: int
    average_positive_words: float
    average_tree_edit_distance: float
    average_dependency_jaccard: float
    average_semantic_similarity: float
    normalized_tree_similarity: float
    composite_similarity: float
    contradiction_ratio: float | None
    entailment_ratio: float | None
    neutral_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DatasetPairScorer:
    def __init__(
        self,
        spacy_model: str,
        semantic_model: str,
        nli_model: str | None = None,
        nli_device: int = -1,
    ) -> None:
        try:
            import spacy
            from sentence_transformers import SentenceTransformer
            from zss import Node, simple_distance
        except ImportError as error:
            raise ImportError("Install the project 'syntax-figures' extra") from error
        self.nlp = spacy.load(spacy_model)
        self.semantic_model = SentenceTransformer(semantic_model)
        self.Node = Node
        self.simple_distance = simple_distance
        self.nli_pipeline = None
        if nli_model:
            try:
                from transformers import pipeline
            except ImportError as error:
                raise ImportError("Install the project 'transformers' extra") from error
            self.nli_pipeline = pipeline(
                "text-classification", model=nli_model, device=nli_device
            )

    def _tree(self, token):
        node = self.Node(token.text)
        for child in token.children:
            node.addkid(self._tree(child))
        return node

    @staticmethod
    def _root(document):
        roots = [token for token in document if token.head == token]
        if not roots:
            raise ValueError("Dependency parser did not produce a root token")
        return roots[0]

    @staticmethod
    def _edges(document) -> set[tuple[str, str, str]]:
        return {
            (token.head.text, token.dep_, token.text)
            for token in document
            if token.head != token
        }

    def __call__(self, positive: str, negative: str) -> PairSimilarity:
        positive_doc = self.nlp(positive)
        negative_doc = self.nlp(negative)
        tree_distance = float(
            self.simple_distance(
                self._tree(self._root(positive_doc)),
                self._tree(self._root(negative_doc)),
            )
        )
        positive_edges = self._edges(positive_doc)
        negative_edges = self._edges(negative_doc)
        union = positive_edges | negative_edges
        jaccard = (
            len(positive_edges & negative_edges) / len(union) if union else 1.0
        )
        embeddings = self.semantic_model.encode(
            [positive, negative], normalize_embeddings=True
        )
        semantic = float(np.dot(embeddings[0], embeddings[1]))
        nli_label = None
        if self.nli_pipeline is not None:
            prediction = self.nli_pipeline(f"{positive} </s></s> {negative}")[0]
            nli_label = str(prediction["label"]).lower()
            for expected in ("contradiction", "entailment", "neutral"):
                if expected in nli_label:
                    nli_label = expected
                    break
        return PairSimilarity(
            tree_edit_distance=tree_distance,
            dependency_jaccard=float(jaccard),
            semantic_similarity=semantic,
            positive_word_count=max(len(positive.split()), 1),
            nli_label=nli_label,
        )


def analyze_dataset_similarity(
    annotations_path: Path,
    scorer,
) -> DatasetSimilarityReport:
    with annotations_path.open("r", encoding="utf-8") as file:
        annotations = json.load(file)
    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a JSON object")

    pair_statistics: list[PairSimilarity] = []
    for image_id, annotation in annotations.items():
        if not isinstance(annotation, dict):
            raise ValueError(f"Invalid annotation for {image_id}")
        positives = annotation.get("caption", [])
        negatives = annotation.get("caption_false", [])
        if len(positives) != len(negatives):
            raise ValueError(f"Positive and negative caption counts differ for {image_id}")
        pair_statistics.extend(
            scorer(positive, negative)
            for positive, negative in zip(positives, negatives)
        )
    if not pair_statistics:
        raise ValueError("No positive-negative caption pairs were found")

    count = len(pair_statistics)
    total_words = sum(item.positive_word_count for item in pair_statistics)
    average_words = total_words / count
    average_tree_distance = sum(
        item.tree_edit_distance for item in pair_statistics
    ) / count
    average_jaccard = sum(item.dependency_jaccard for item in pair_statistics) / count
    average_semantic = sum(item.semantic_similarity for item in pair_statistics) / count
    normalized_tree_similarity = 1.0 - (
        sum(item.tree_edit_distance for item in pair_statistics) / total_words
    )
    composite = (
        0.25 * normalized_tree_similarity
        + 0.25 * average_jaccard
        + 0.5 * average_semantic
    )
    labels = [item.nli_label for item in pair_statistics]
    has_nli = all(label is not None for label in labels)

    def ratio(label: str) -> float | None:
        if not has_nli:
            return None
        return sum(value == label for value in labels) / count

    return DatasetSimilarityReport(
        pair_count=count,
        average_positive_words=float(average_words),
        average_tree_edit_distance=float(average_tree_distance),
        average_dependency_jaccard=float(average_jaccard),
        average_semantic_similarity=float(average_semantic),
        normalized_tree_similarity=float(normalized_tree_similarity),
        composite_similarity=float(composite),
        contradiction_ratio=ratio("contradiction"),
        entailment_ratio=ratio("entailment"),
        neutral_ratio=ratio("neutral"),
    )
