import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.syntax_analysis import compute_syntax_interference


class FakeSyntaxScorer:
    def __call__(self, positive, negative):
        return {"negative one": 0.1, "negative two": 0.5, "negative three": 0.9}[negative]


class SyntaxAnalysisTest(unittest.TestCase):
    def test_uses_every_aligned_caption_pair(self):
        annotations = {
            "one.jpg": {
                "caption": ["positive one", "positive two"],
                "caption_false": ["negative one", "negative two"],
            },
            "two.jpg": {
                "caption": ["positive three"],
                "caption_false": ["negative three"],
            },
        }
        features = [
            {
                "image_id": "one.jpg",
                "image_feature": torch.tensor([1.0, 0.0]),
                "text_feature_false": [
                    torch.tensor([0.1, 1.0]),
                    torch.tensor([0.5, 1.0]),
                ],
            },
            {
                "image_id": "two.jpg",
                "image_feature": torch.tensor([1.0, 0.0]),
                "text_feature_false": [torch.tensor([0.9, 0.1])],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation_path = root / "annotations.json"
            feature_path = root / "features.pt"
            annotation_path.write_text(json.dumps(annotations), encoding="utf-8")
            torch.save(features, feature_path)
            result = compute_syntax_interference(
                annotation_path, feature_path, FakeSyntaxScorer()
            )

        self.assertEqual(result.pair_count, 3)
        self.assertEqual(sum(item.sample_count for item in result.bins), 3)
        self.assertGreater(result.pearson_correlation, 0.9)


if __name__ == "__main__":
    unittest.main()
