import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.aligned_encoder import ProjectedFeatureEncoder
from saita.models import MappingNetwork


class RawFeatureEncoder:
    def encode_image(self, image_path):
        return torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    def encode_text(self, texts):
        return torch.ones(len(texts), 4)


class AlignedEncoderTest(unittest.TestCase):
    def test_projection_encoder_loads_components_and_normalizes(self):
        image_mapping = MappingNetwork(4, 8, 4, residual_layers=1, dropout=0.0)
        text_mapping = MappingNetwork(4, 8, 4, residual_layers=1, dropout=0.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_checkpoint = root / "image.pt"
            text_checkpoint = root / "text.pt"
            torch.save(image_mapping.state_dict(), image_checkpoint)
            torch.save(text_mapping.state_dict(), text_checkpoint)
            encoder = ProjectedFeatureEncoder(
                RawFeatureEncoder(),
                image_checkpoint,
                text_checkpoint,
                torch.device("cpu"),
                input_dim=4,
                hidden_dim=8,
                output_dim=4,
                residual_layers=1,
                dropout=0.0,
            )
            image = encoder.encode_image(root / "unused.jpg")
            text = encoder.encode_text(["one", "two"])

        self.assertEqual(image.shape, (1, 4))
        self.assertEqual(text.shape, (2, 4))
        self.assertTrue(torch.allclose(image.norm(dim=-1), torch.ones(1)))
        self.assertTrue(torch.allclose(text.norm(dim=-1), torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
