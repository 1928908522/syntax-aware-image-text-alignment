"""Dependency-graph and cross-modal attention layers."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


RELATION_GROUPS = {
    "agent": "core",
    "auxiliary": "core",
    "auxiliary__passive_": "core",
    "direct_object": "core",
    "expletive": "core",
    "nominal_subject": "core",
    "nominal_subject__passive_": "core",
    "object_predicate": "core",
    "open_clausal_complement": "core",
    "root": "core",
    "copula": "core",
    "clausal_complement": "core",
    "clausal_subject": "core",
    "clausal_subject__passive_": "core",
    "dative": "core",
    "adjectival_complement": "modifiers",
    "adjectival_modifier": "modifiers",
    "adverbial_modifier": "modifiers",
    "appositional_modifier": "modifiers",
    "attribute": "modifiers",
    "clausal_modifier_of_noun__adjectival_clause_": "modifiers",
    "determiner": "modifiers",
    "modifier_of_nominal": "modifiers",
    "noun_phrase_as_adverbial_modifier": "modifiers",
    "numeric_modifier": "modifiers",
    "particle": "modifiers",
    "possession_modifier": "modifiers",
    "prepositional_modifier": "modifiers",
    "relative_clause_modifier": "modifiers",
    "modifier_of_quantifier": "modifiers",
    "negation_modifier": "modifiers",
    "predet": "modifiers",
    "meta_modifier": "modifiers",
    "adverbial_clause_modifier": "clauses",
    "complement_of_preposition": "clauses",
    "marker": "clauses",
    "object_of_preposition": "clauses",
    "case_marking": "clauses",
    "compound": "conjunction",
    "conjunct": "conjunction",
    "coordinating_conjunction": "conjunction",
    "parataxis": "conjunction",
    "pre_correlative_conjunction": "conjunction",
    "unclassified_dependent": "other",
    "punctuation": "other",
    "discourse_element": "other",
    "interjection": "other",
}


class PositionalEncoding(nn.Module):
    def __init__(self, dimension: int, max_length: int = 5000) -> None:
        super().__init__()
        encoding = torch.zeros(max_length, dimension)
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, dimension, 2, dtype=torch.float32)
            * (-math.log(10000.0) / dimension)
        )
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("pe", encoding)

    def forward(self, features: torch.Tensor, position: int = 0) -> torch.Tensor:
        if features.ndim == 1:
            return features + self.pe[position]
        return features + self.pe[: features.shape[0]]


class CrossAttention(nn.Module):
    def __init__(
        self, query_dim: int, key_dim: int, value_dim: int, attention_dim: int
    ) -> None:
        super().__init__()
        self.q_dim = query_dim
        self.k_dim = key_dim
        self.v_dim = value_dim
        self.D_out = attention_dim
        self.W_q = nn.Linear(query_dim, attention_dim)
        self.W_k = nn.Linear(key_dim, attention_dim)
        self.W_v = nn.Linear(value_dim, attention_dim)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        projected_query = self.W_q(query)
        projected_key = self.W_k(key)
        projected_value = self.W_v(value)
        logits = projected_query @ projected_key.transpose(-2, -1)
        weights = torch.softmax(logits / math.sqrt(self.D_out), dim=-1)
        return weights @ projected_value


class MultiHeadCrossAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        num_heads: int,
        attention_dim: int,
    ) -> None:
        super().__init__()
        self.attentions = nn.ModuleList(
            CrossAttention(query_dim, key_dim, value_dim, attention_dim)
            for _ in range(num_heads)
        )
        self.D_out = attention_dim
        self.num_heads = num_heads
        self.W = nn.Linear(attention_dim * num_heads, query_dim)

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        heads = [attention(query, key, value) for attention in self.attentions]
        return self.W(torch.cat(heads, dim=-1))


class CrossAttentionEncoderLayer(nn.Module):
    def __init__(
        self,
        query_dim: int,
        key_dim: int,
        value_dim: int,
        num_heads: int,
        feedforward_dim: int,
        attention_dim: int,
    ) -> None:
        super().__init__()
        self.q_dim = query_dim
        self.k_dim = key_dim
        self.v_dim = value_dim
        self.attn = MultiHeadCrossAttention(
            query_dim, key_dim, value_dim, num_heads, attention_dim
        )
        self.norm = nn.LayerNorm(query_dim)
        self.ffn = nn.Sequential(
            nn.Linear(query_dim, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, query_dim),
        )

    def forward(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        query = query.unsqueeze(0)
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)
        output = self.norm(query + self.attn(query, key, value))
        output = self.norm(output + self.ffn(output))
        return output.squeeze(0)


class GraphAttention(nn.Module):
    """Aggregate dependency nodes from leaves toward sentence roots."""

    def __init__(
        self,
        embedding_dim: int = 768,
        num_heads: int = 3,
        feedforward_dim: int = 256,
        attention_dim: int = 512,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        layer_args = (
            embedding_dim,
            embedding_dim,
            embedding_dim,
            num_heads,
            feedforward_dim,
            attention_dim,
        )
        self.core_net = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.modifiers_net = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.clauses_net = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.conjunction_net = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.other_net = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.pos = PositionalEncoding(embedding_dim)
        self.net_set = {
            "core": self.core_net,
            "modifiers": self.modifiers_net,
            "clauses": self.clauses_net,
            "conjunction": self.conjunction_net,
            "other": self.other_net,
        }
        self.terminal_net = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.ReLU(),
            nn.Linear(feedforward_dim, embedding_dim),
        )

    def _aggregate_node(
        self,
        graph: dict[int, dict[str, list[Any]]],
        features: dict[int, torch.Tensor],
        node_id: int,
        visited: set[int],
    ) -> torch.Tensor:
        if node_id in visited or node_id not in graph:
            return features[node_id]
        visited.add(node_id)

        current = features[node_id]
        aggregated = []
        adjacency = graph[node_id]
        for child_id, relation_id, relation_name in zip(
            adjacency["pre_node"],
            adjacency["relation"],
            adjacency["relation_name"],
        ):
            child = self._aggregate_node(graph, features, child_id, visited)
            query = 0.5 * (child + features[relation_id])
            # Preserve the original doubled residual. / 保留原方法中的双重残差形式。
            query = query + self.pos(query)
            key = current + self.pos(current)
            relation_group = RELATION_GROUPS.get(relation_name, "other")
            for layer in self.net_set[relation_group]:
                query = layer(query, key, key)
            aggregated.append(query)

        if aggregated:
            features[node_id] = torch.stack(aggregated).mean(dim=0)
        return features[node_id]

    def forward(
        self,
        graph: dict[int, dict[str, list[Any]]],
        features: dict[int, torch.Tensor],
        root_nodes: set[int],
    ) -> torch.Tensor:
        if not root_nodes:
            raise ValueError("A dependency graph must contain at least one root node")
        visited: set[int] = set()
        for node_id in graph:
            self._aggregate_node(graph, features, node_id, visited)
        roots = torch.stack([features[node_id] for node_id in root_nodes])
        return self.terminal_net(roots.mean(dim=0))
