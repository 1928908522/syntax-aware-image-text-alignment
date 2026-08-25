import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.feature_analysis import DEFAULT_NEGATIVE_KEYS
from saita.evaluation.retrieval_metrics import evaluate_retrieval


def build_records():
    positive_sets = (
        (torch.tensor([0.6, 0.8]), torch.tensor([0.9, 0.43589])),
        (torch.tensor([0.8, 0.6]), torch.tensor([0.43589, 0.9])),
    )
    images = (torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]))
    records = []
    for index, (image, positives) in enumerate(zip(images, positive_sets)):
        record = {
            "image_id": f"{index}.jpg",
            "image_feature": image,
            "text_feature": list(positives),
        }
        for key in DEFAULT_NEGATIVE_KEYS:
            record[key] = [image.clone(), image.clone()]
        records.append(record)
    return records


class RetrievalEvaluationTest(unittest.TestCase):
    def test_standard_protocol_uses_multi_positive_recall(self):
        report = evaluate_retrieval(build_records(), "standard")

        self.assertEqual(report.recall[1], 1.0)
        self.assertEqual(report.query_count, 4)
        self.assertGreater(report.mean_reciprocal_rank, 0.5)
        self.assertLess(report.hard_negative_accuracy, report.recall[1])

    def test_perturbations_reduce_fine_grained_ranks(self):
        standard = evaluate_retrieval(build_records(), "standard")
        perturbed = evaluate_retrieval(build_records(), "perturbed")

        self.assertLess(perturbed.recall[1], standard.recall[1])
        self.assertLess(perturbed.mean_reciprocal_rank, standard.mean_reciprocal_rank)
        self.assertLess(perturbed.mean_margin, standard.mean_margin)


if __name__ == "__main__":
    unittest.main()
