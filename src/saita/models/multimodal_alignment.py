"""Syntax-aware multimodal alignment model. / 句法感知的多模态对齐模型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from sklearn.feature_selection import mutual_info_regression
from torch import nn

from saita.models.graph_attention import CrossAttentionEncoderLayer, GraphAttention
from saita.models.projection import MappingNetwork


def mutual_information_weight(first: torch.Tensor, second: torch.Tensor) -> float:
    """Estimate a bounded, non-differentiable guidance weight."""
    first_values = first.detach().float().cpu().numpy().reshape(-1, 1)
    second_values = second.detach().float().cpu().numpy()
    score = float(mutual_info_regression(first_values, second_values)[0])
    return score / (score + 1.0)


@dataclass(frozen=True)
class AlignmentOutput:
    image_global: torch.Tensor
    text_global: torch.Tensor
    image_fine: torch.Tensor
    text_fine: torch.Tensor


class MultimodalAlignment(nn.Module):
    """Combine mapping, dependency-graph, and cross-modal attention modules."""

    def __init__(
        self,
        text_encoder: MappingNetwork,
        image_encoder: MappingNetwork,
        graph_attention: GraphAttention,
        embedding_dim: int = 768,
        num_heads: int = 3,
        feedforward_dim: int = 512,
        attention_dim: int = 768,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        # Preserve checkpoint field names. / 保留历史字段名以兼容组件权重。
        self.TM_model = text_encoder
        self.IM_model = image_encoder
        self.GA_model = graph_attention
        layer_args = (
            embedding_dim,
            embedding_dim,
            embedding_dim,
            num_heads,
            feedforward_dim,
            attention_dim,
        )
        self.t2i_model = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.i2t_model = nn.ModuleList(
            CrossAttentionEncoderLayer(*layer_args) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(embedding_dim)

    @staticmethod
    def _attend(
        query: torch.Tensor,
        context: torch.Tensor,
        layers: nn.ModuleList,
    ) -> torch.Tensor:
        output = query.clone()
        for layer in layers:
            output = layer(output, context, context)
        return output

    def forward(
        self,
        graphs: list[dict[int, dict[str, list[Any]]]],
        node_features: list[dict[int, torch.Tensor]],
        root_nodes: list[set[int]],
        caption_features: list[torch.Tensor],
        image_features: list[torch.Tensor],
        object_features: list[list[torch.Tensor]],
    ) -> AlignmentOutput:
        image_global_batch = []
        text_global_batch = []
        image_fine_batch = []
        text_fine_batch = []

        for index in range(len(image_features)):
            if not object_features[index]:
                raise ValueError("Stage 1-2 requires at least one object per image")

            image_global = self.norm(self.IM_model(image_features[index]))
            objects = [
                self.norm(self.IM_model(feature))
                for feature in object_features[index]
            ]
            text_global = self.norm(self.TM_model(caption_features[index]))
            mapped_nodes = {
                node_id: self.norm(self.TM_model(feature))
                for node_id, feature in node_features[index].items()
            }
            graph_feature = self.GA_model(
                graphs[index], mapped_nodes, root_nodes[index]
            )

            # Update the list instead of only the loop variable. / 更新列表而非仅修改循环变量。
            objects = [
                0.5
                * (
                    feature
                    + mutual_information_weight(image_global, feature) * image_global
                )
                for feature in objects
            ]
            guided_graph = graph_feature
            for node_id in root_nodes[index]:
                guided_graph = guided_graph + (
                    mutual_information_weight(graph_feature, mapped_nodes[node_id])
                    * mapped_nodes[node_id]
                )
            guided_graph = guided_graph / (len(root_nodes[index]) + 1)

            image_fine = torch.stack(
                [self._attend(guided_graph, obj, self.t2i_model) for obj in objects]
            ).mean(dim=0)
            text_fine = torch.stack(
                [
                    self._attend(image_global, mapped_nodes[node_id], self.i2t_model)
                    for node_id in root_nodes[index]
                ]
            ).mean(dim=0)

            image_global_batch.append(image_global)
            text_global_batch.append(text_global)
            image_fine_batch.append(image_fine)
            text_fine_batch.append(text_fine)

        return AlignmentOutput(
            image_global=torch.stack(image_global_batch),
            text_global=torch.stack(text_global_batch),
            image_fine=torch.stack(image_fine_batch),
            text_fine=torch.stack(text_fine_batch),
        )
