"""Dependency graph construction for caption features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spacy
import torch

from saita.data.feature_encoders import FeatureEncoder


def normalize_relation_name(dependency_label: str) -> str:
    """Convert a spaCy dependency label into the model's relation vocabulary."""
    explanation = spacy.explain(dependency_label) or dependency_label
    normalized = explanation
    for character in " ():-":
        normalized = normalized.replace(character, "_")
    return normalized


@dataclass(frozen=True)
class SyntaxGraphFeatures:
    secondary_node: dict[int, dict[str, list[Any]]]
    embs_set: dict[int, torch.Tensor]
    terminal_node: set[int]
    caption_embed: torch.Tensor


def build_syntax_graph(
    caption: str,
    nlp,
    encoder: FeatureEncoder,
) -> SyntaxGraphFeatures:
    """Parse one caption and encode its word and dependency-relation nodes."""
    doc = nlp(caption)
    if len(doc) == 0:
        raise ValueError("Cannot build a syntax graph from an empty caption")

    token_node_ids = {token.i: index for index, token in enumerate(doc)}
    next_node_id = len(token_node_ids)
    relation_node_ids: dict[str, int] = {}
    embeddings: dict[int, torch.Tensor] = {}

    for token in doc:
        embeddings[token_node_ids[token.i]] = encoder.encode_text(token.text)

    secondary_node: dict[int, dict[str, list[Any]]] = {}
    roots: set[int] = set()

    for token in doc:
        relation_name = normalize_relation_name(token.dep_)
        if relation_name not in relation_node_ids:
            relation_node_ids[relation_name] = next_node_id
            embeddings[next_node_id] = encoder.encode_text(relation_name)
            next_node_id += 1

        node_id = token_node_ids[token.i]
        head_id = token_node_ids[token.head.i]
        relation_id = relation_node_ids[relation_name]
        adjacency = secondary_node.setdefault(
            head_id,
            {"pre_node": [], "relation": [], "relation_name": []},
        )
        adjacency["pre_node"].append(node_id)
        adjacency["relation"].append(relation_id)
        adjacency["relation_name"].append(relation_name)

        if token.head.i == token.i:
            roots.add(node_id)

    if not roots:
        raise ValueError(f"spaCy did not produce a root node for caption: {caption!r}")

    return SyntaxGraphFeatures(
        secondary_node=secondary_node,
        embs_set=embeddings,
        terminal_node=roots,
        caption_embed=encoder.encode_text(caption),
    )
