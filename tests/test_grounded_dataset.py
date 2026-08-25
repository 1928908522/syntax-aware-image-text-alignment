import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.training.grounded_dataset import GroundedFeatureDataset


class GroundedDatasetTest(unittest.TestCase):
    def test_replacements_merge_by_image_and_caption(self):
        base = [
            {
                "image_id": "image-1",
                "caption": "the correct caption",
                "image_feature": torch.randn(1, 4),
                "caption_embed": torch.randn(1, 4),
                "obj_feature": [torch.randn(1, 4)],
                "secondary_node": {0: {"pre_node": [0]}},
                "embs_set": {0: torch.zeros(1, 4)},
                "terminal_node": {0},
            }
        ]
        replacement = [
            {
                "image_id": "image-1",
                "caption": "the correct caption",
                "secondary_node": {1: {"pre_node": [1]}},
                "embs_set": {1: torch.ones(1, 4)},
                "terminal_node": {1},
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base_path = root / "base.pt"
            replacement_path = root / "replacement.pt"
            torch.save(base, base_path)
            torch.save(replacement, replacement_path)
            dataset = GroundedFeatureDataset([base_path], [replacement_path])
            sample = dataset[0]

        self.assertEqual(dataset.matched_samples, 1)
        self.assertEqual(sample["terminal_node"], {1})
        self.assertTrue(torch.equal(sample["embs_set"][1], torch.ones(1, 4)))


if __name__ == "__main__":
    unittest.main()
