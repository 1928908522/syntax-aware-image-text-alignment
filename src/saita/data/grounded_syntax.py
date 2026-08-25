"""Visually grounded syntax feature construction. / 视觉增强句法特征构建。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image
from tqdm import tqdm

from saita.data.feature_encoders import FeatureEncoder
from saita.data.alignment_features import ImageCaptions, resolve_image
from saita.data.syntax_graph import SyntaxGraphFeatures, build_syntax_graph
from saita.models.projection import MappingNetwork
from saita.visual_grounding import RCCF, apply_grounding_mask, predict_mask


@torch.inference_mode()
def build_visual_syntax_graph(
    caption: str,
    image: Image.Image,
    nlp,
    feature_encoder: FeatureEncoder,
    grounding_model: RCCF,
    image_mapping: MappingNetwork,
    device: torch.device,
    noun_tags: frozenset[str] = frozenset({"NN", "NNS"}),
    image_size: int = 224,
) -> tuple[SyntaxGraphFeatures, int]:
    """Replace noun-node text features with text/local-image averages."""
    doc = nlp(caption)
    graph = build_syntax_graph(caption, lambda _caption: doc, feature_encoder)
    token_node_ids = {token.i: index for index, token in enumerate(doc)}
    localized_nodes = 0

    for token in doc:
        if token.tag_ not in noun_tags:
            continue
        expression_features = torch.stack(
            [
                feature_encoder.encode_text(token.head.text).squeeze(0).float(),
                feature_encoder.encode_text(token.text).squeeze(0).float(),
            ]
        )
        mask = predict_mask(
            grounding_model,
            image,
            expression_features,
            device,
            image_size=image_size,
        )
        localized_image = apply_grounding_mask(image, mask, image_size=image_size)
        localized_feature = feature_encoder.encode_image(localized_image).float().to(device)
        mapped_visual_feature = image_mapping(localized_feature).detach().cpu()
        node_id = token_node_ids[token.i]
        text_feature = graph.embs_set[node_id].float()
        if text_feature.shape != mapped_visual_feature.shape:
            raise ValueError(
                "Text and mapped visual node features must have matching shapes: "
                f"{text_feature.shape} != {mapped_visual_feature.shape}"
            )
        graph.embs_set[node_id] = 0.5 * (
            text_feature + mapped_visual_feature
        )
        localized_nodes += 1

    return graph, localized_nodes


def build_grounded_syntax_features(
    annotations: Sequence[ImageCaptions],
    image_roots: Sequence[Path],
    nlp,
    feature_encoder: FeatureEncoder,
    grounding_model: RCCF,
    image_mapping: MappingNetwork,
    device: torch.device,
    noun_tags: frozenset[str] = frozenset({"NN", "NNS"}),
    image_size: int = 224,
    skip_errors: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build replacement syntax graphs keyed by image ID and exact caption."""
    replacements = []
    failed_images = 0
    localized_nodes = 0

    for record in tqdm(annotations, desc="Building Stage 2 replacements"):
        try:
            image_path = resolve_image(record.image_id, image_roots)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            for caption in record.captions:
                graph, node_count = build_visual_syntax_graph(
                    caption=caption,
                    image=image,
                    nlp=nlp,
                    feature_encoder=feature_encoder,
                    grounding_model=grounding_model,
                    image_mapping=image_mapping,
                    device=device,
                    noun_tags=noun_tags,
                    image_size=image_size,
                )
                localized_nodes += node_count
                replacements.append(
                    {
                        "image_id": record.image_id,
                        "caption": caption,
                        "secondary_node": graph.secondary_node,
                        "embs_set": graph.embs_set,
                        "terminal_node": graph.terminal_node,
                    }
                )
        except Exception:
            failed_images += 1
            if not skip_errors:
                raise

    return replacements, {
        "images": len(annotations),
        "samples": len(replacements),
        "localized_nodes": localized_nodes,
        "failed_images": failed_images,
    }


def save_grounded_syntax_features(
    replacements: list[dict[str, Any]], output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(replacements, output_path)
