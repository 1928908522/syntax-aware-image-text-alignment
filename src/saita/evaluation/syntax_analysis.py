"""Syntactic-interference correlation analysis used by table1.png."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from saita.evaluation.feature_analysis import as_vector, load_feature_shard


@dataclass(frozen=True)
class SyntaxBin:
    interval: str
    sample_count: int
    mean_image_text_similarity: float


@dataclass(frozen=True)
class SyntaxInterferenceResult:
    bins: list[SyntaxBin]
    spearman_correlation: float
    spearman_p_value: float
    pearson_correlation: float
    pearson_p_value: float
    syntax_mean: float
    syntax_std: float
    pair_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SyntaxSimilarityScorer:
    """Combine dependency-tree, dependency-edge, and semantic similarity."""

    def __init__(self, spacy_model: str, semantic_model: str) -> None:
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

    def __call__(self, positive: str, negative: str) -> float:
        positive_doc = self.nlp(positive)
        negative_doc = self.nlp(negative)
        tree_distance = self.simple_distance(
            self._tree(self._root(positive_doc)),
            self._tree(self._root(negative_doc)),
        )
        denominator = max(len(positive.split()), len(negative.split()), 1)
        tree_similarity = 1.0 - tree_distance / denominator
        positive_edges = self._edges(positive_doc)
        negative_edges = self._edges(negative_doc)
        union = positive_edges | negative_edges
        edge_similarity = (
            len(positive_edges & negative_edges) / len(union) if union else 1.0
        )
        embeddings = self.semantic_model.encode(
            [positive, negative], normalize_embeddings=True
        )
        semantic_similarity = float(np.dot(embeddings[0], embeddings[1]))
        score = (
            0.25 * tree_similarity
            + 0.25 * edge_similarity
            + 0.5 * max(0.0, semantic_similarity)
        )
        return float(np.clip(score, 0.0, 1.0))


def compute_syntax_interference(
    annotations_path: Path,
    feature_path: Path,
    scorer,
    negative_feature_key: str = "text_feature_false",
    bin_width: float = 0.1,
) -> SyntaxInterferenceResult:
    """Correlate caption structure with image-negative feature similarity."""
    if bin_width <= 0 or bin_width > 1:
        raise ValueError("bin_width must be in (0, 1]")
    with annotations_path.open("r", encoding="utf-8") as file:
        annotations = json.load(file)
    if not isinstance(annotations, dict):
        raise ValueError("Annotations must be a JSON object")
    records = load_feature_shard(feature_path)
    items = list(annotations.items())
    if len(items) != len(records):
        raise ValueError("Annotation and feature shard lengths differ")

    syntax_scores = []
    image_text_similarities = []
    for index, ((image_id, annotation), record) in enumerate(zip(items, records)):
        if record.get("image_id") not in (None, image_id):
            raise ValueError(f"Image mismatch at index {index}")
        positives = annotation.get("caption", [])
        negatives = annotation.get("caption_false", [])
        negative_features = record.get(negative_feature_key, [])
        if not (len(positives) == len(negatives) == len(negative_features)):
            raise ValueError(f"Caption and feature counts differ for {image_id}")
        image = as_vector(record["image_feature"], "image_feature")
        for positive, negative, negative_feature in zip(
            positives, negatives, negative_features
        ):
            feature = as_vector(negative_feature, negative_feature_key)
            if feature.shape != image.shape:
                raise ValueError(f"Feature dimensions differ for {image_id}")
            syntax_scores.append(scorer(positive, negative))
            image_text_similarities.append(float(np.dot(image, feature)))

    if len(syntax_scores) < 2:
        raise ValueError("At least two caption pairs are required")
    syntax_array = np.asarray(syntax_scores, dtype=np.float64)
    similarity_array = np.asarray(image_text_similarities, dtype=np.float64)
    try:
        from scipy.stats import pearsonr, spearmanr
    except ImportError as error:
        raise ImportError("scipy is required for correlation analysis") from error
    spearman = spearmanr(syntax_array, similarity_array)
    pearson = pearsonr(syntax_array, similarity_array)

    edges = np.arange(0.0, 1.0 + bin_width, bin_width)
    if edges[-1] < 1.0:
        edges = np.append(edges, 1.0)
    bin_indices = np.clip(np.digitize(syntax_array, edges, right=False) - 1, 0, len(edges) - 2)
    bins = []
    for index in range(len(edges) - 1):
        selected = similarity_array[bin_indices == index]
        if selected.size:
            bins.append(
                SyntaxBin(
                    interval=f"{edges[index]:.1f}-{edges[index + 1]:.1f}",
                    sample_count=int(selected.size),
                    mean_image_text_similarity=float(selected.mean()),
                )
            )
    return SyntaxInterferenceResult(
        bins=bins,
        spearman_correlation=float(spearman.statistic),
        spearman_p_value=float(spearman.pvalue),
        pearson_correlation=float(pearson.statistic),
        pearson_p_value=float(pearson.pvalue),
        syntax_mean=float(syntax_array.mean()),
        syntax_std=float(syntax_array.std()),
        pair_count=len(syntax_array),
    )


def save_syntax_statistics(result: SyntaxInterferenceResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
