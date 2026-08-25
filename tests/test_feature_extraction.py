import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.feature_extraction import (
    extract_features,
    load_evaluation_samples,
    merge_feature_sets,
)


class FakeEncoder:
    def encode_image(self, image_path):
        return torch.tensor([[3.0, 4.0]])

    def encode_text(self, texts):
        return torch.arange(len(texts) * 2, dtype=torch.float32).reshape(-1, 2)


class FeatureExtractionTest(unittest.TestCase):
    def test_load_and_extract_common_feature_format(self):
        annotations = {
            "image.jpg": {
                "caption": ["positive one", "positive two"],
                "caption_false": ["negative one"],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotations_path = root / "annotations.json"
            annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
            (root / "image.jpg").write_bytes(b"test")
            output_path = root / "features.pt"
            samples = load_evaluation_samples(annotations_path)
            records = extract_features(samples, root, output_path, FakeEncoder())

        self.assertEqual(records[0]["image_id"], "image.jpg")
        self.assertEqual(records[0]["image_feature"].shape, (2,))
        self.assertEqual(len(records[0]["text_feature"]), 2)
        self.assertEqual(len(records[0]["text_feature_false"]), 1)
        self.assertEqual(records[0]["image_feature"].device.type, "cpu")

    def test_merge_feature_sets_uses_labels(self):
        first = [{
            "image_id": "image.jpg",
            "image_feature": torch.ones(2),
            "text_feature": [torch.ones(2)],
            "text_feature_false": [torch.zeros(2)],
        }]
        second = [{
            "image_id": "image.jpg",
            "image_feature": torch.ones(2),
            "text_feature": [torch.ones(2)],
            "text_feature_false": [torch.full((2,), 2.0)],
        }]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_path = root / "build1.pt"
            second_path = root / "neutral.pt"
            output_path = root / "all.pt"
            torch.save(first, first_path)
            torch.save(second, second_path)
            merged = merge_feature_sets(
                {"build1": first_path, "neutral": second_path}, output_path
            )

        self.assertIn("text_feature_build1", merged[0])
        self.assertIn("text_feature_neutral", merged[0])
        self.assertTrue(
            torch.equal(merged[0]["text_feature_neutral"][0], torch.full((2,), 2.0))
        )


if __name__ == "__main__":
    unittest.main()
