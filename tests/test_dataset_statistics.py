import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.dataset_statistics import (
    PairSimilarity,
    analyze_dataset_similarity,
)


class FakePairScorer:
    def __init__(self):
        self.index = 0

    def __call__(self, positive, negative):
        values = (
            PairSimilarity(1.0, 0.5, 0.8, 4, "contradiction"),
            PairSimilarity(2.0, 0.25, 0.4, 6, "neutral"),
        )
        value = values[self.index]
        self.index += 1
        return value


class DatasetStatisticsTest(unittest.TestCase):
    def test_aggregates_every_caption_pair(self):
        annotations = {
            "image.jpg": {
                "caption": ["positive one", "positive two"],
                "caption_false": ["negative one", "negative two"],
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(annotations), encoding="utf-8")
            report = analyze_dataset_similarity(path, FakePairScorer())

        self.assertEqual(report.pair_count, 2)
        self.assertEqual(report.average_positive_words, 5.0)
        self.assertAlmostEqual(report.average_tree_edit_distance, 1.5)
        self.assertAlmostEqual(report.normalized_tree_similarity, 0.7)
        self.assertAlmostEqual(report.contradiction_ratio, 0.5)
        self.assertAlmostEqual(report.neutral_ratio, 0.5)
        self.assertEqual(report.entailment_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
