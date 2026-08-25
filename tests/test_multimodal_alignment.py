import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.models import GraphAttention, MappingNetwork, MultimodalAlignment
from saita.training.contrastive_loss import SymmetricContrastiveLoss


class MultimodalAlignmentTest(unittest.TestCase):
    def test_mapping_network_preserves_shape(self):
        model = MappingNetwork(
            input_dim=4,
            hidden_dim=8,
            output_dim=4,
            residual_layers=1,
            dropout=0.0,
        )
        self.assertEqual(model(torch.randn(2, 4)).shape, (2, 4))

    def test_contrastive_loss_backpropagates(self):
        image = torch.randn(3, 4, requires_grad=True)
        text = torch.randn(3, 4, requires_grad=True)
        loss = SymmetricContrastiveLoss()(image, text)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(image.grad)

    @patch("saita.models.multimodal_alignment.mutual_information_weight", return_value=0.0)
    def test_graph_model_preserves_single_item_batch(self, _weight):
        image_encoder = MappingNetwork(4, 8, 4, residual_layers=1, dropout=0.0)
        text_encoder = MappingNetwork(4, 8, 4, residual_layers=1, dropout=0.0)
        graph_attention = GraphAttention(
            embedding_dim=4,
            num_heads=1,
            feedforward_dim=8,
            attention_dim=4,
            num_layers=1,
        )
        model = MultimodalAlignment(
            text_encoder=text_encoder,
            image_encoder=image_encoder,
            graph_attention=graph_attention,
            embedding_dim=4,
            num_heads=1,
            feedforward_dim=8,
            attention_dim=4,
            num_layers=1,
        )
        graph = {
            1: {
                "pre_node": [0, 1],
                "relation": [2, 3],
                "relation_name": ["nominal_subject", "root"],
            }
        }
        nodes = {node_id: torch.randn(4) for node_id in range(4)}

        output = model(
            graphs=[graph],
            node_features=[nodes],
            root_nodes=[{1}],
            caption_features=[torch.randn(4)],
            image_features=[torch.randn(4)],
            object_features=[[torch.randn(4)]],
        )

        self.assertEqual(output.image_global.shape, (1, 4))
        self.assertEqual(output.text_global.shape, (1, 4))
        self.assertEqual(output.image_fine.shape, (1, 4))
        self.assertEqual(output.text_fine.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
