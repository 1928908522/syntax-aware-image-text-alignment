import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.visual_grounding.dataset import (
    GroundingDataset,
    collate_grounding,
    prepare_grounding_samples,
)
from saita.visual_grounding.losses import GroundingLoss
from saita.visual_grounding.rccf import RCCF


class FakeTextEncoder:
    def encode_text(self, text):
        return torch.full((768,), float(len(text)))


class VisualGroundingTest(unittest.TestCase):
    def test_prepare_and_collate_grounding_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "example.jpg"
            Image.new("RGB", (100, 50), "white").save(image_path)
            annotation_path = root / "annotations.pkl"
            with annotation_path.open("wb") as handle:
                pickle.dump(
                    [
                        {
                            "image_id": image_path.name,
                            "box": [10, 5, 20, 10],
                            "caption": ["white", "object"],
                        }
                    ],
                    handle,
                )

            samples, stats = prepare_grounding_samples(
                annotation_path,
                [root],
                FakeTextEncoder(),
                image_size=32,
            )
            shard = root / "grounding.pt"
            torch.save(samples, shard)
            dataset = GroundingDataset([shard], image_size=32)
            batch = collate_grounding([dataset[0]])

        self.assertEqual(stats["samples"], 1)
        self.assertEqual(batch.images.shape, (1, 3, 32, 32))
        self.assertEqual(batch.targets.shape, (1, 32, 32))
        self.assertEqual(batch.caption_embeddings.shape, (1, 2, 768))
        self.assertEqual(batch.token_lengths.tolist(), [2])

    def test_rccf_output_and_loss_shapes(self):
        model = RCCF()
        model.eval()
        with torch.no_grad():
            output = model(
                torch.randn(1, 3, 64, 64),
                torch.randn(1, 2, 768),
                torch.tensor([2]),
            )
        loss, components = GroundingLoss()(output, torch.zeros_like(output))

        self.assertEqual(output.shape, (1, 64, 64))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(set(components), {"bce", "dice"})


if __name__ == "__main__":
    unittest.main()
