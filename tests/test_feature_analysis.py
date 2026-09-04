import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.evaluation.feature_analysis import (
    DEFAULT_NEGATIVE_KEYS,
    collect_kde_similarity_samples,
    collect_perturbation_triplets,
    compute_distribution_overlap,
    compute_margin_statistics,
    sample_triplet_distances,
    shared_bin_edges,
)


def feature_records():
    records = []
    for index in range(3):
        image = torch.tensor([1.0, 0.0]) if index != 1 else torch.tensor([0.0, 1.0])
        positive = image.clone()
        record = {
            "image_id": f"{index}.jpg",
            "image_feature": image,
            "text_feature": [positive],
        }
        for negative_index, key in enumerate(DEFAULT_NEGATIVE_KEYS):
            record[key] = [torch.tensor([-1.0, 0.0]) if index != 1 else torch.tensor([1.0, 0.0])]
        records.append(record)
    return records


class FeatureAnalysisTest(unittest.TestCase):
    def test_collects_all_perturbations_and_margin(self):
        triplets = collect_perturbation_triplets(feature_records())
        statistics = compute_margin_statistics(triplets)

        self.assertEqual(len(triplets.image), 15)
        self.assertEqual(triplets.perturbation.tolist()[:5], [0, 1, 2, 3, 4])
        self.assertEqual(statistics.accuracy, 1.0)
        self.assertGreater(statistics.mean, 0)

    def test_kde_sampling_includes_global_and_local_negatives(self):
        records = feature_records()
        samples = collect_kde_similarity_samples(
            records, max_negative_samples=100, seed=7
        )

        self.assertEqual(len(samples.positive), 3)
        self.assertEqual(len(samples.negative), 21)
        self.assertTrue(np.allclose(samples.positive, 1.0))

    def test_kde_negative_sampling_is_bounded_and_deterministic(self):
        records = feature_records()
        first = collect_kde_similarity_samples(
            records, max_negative_samples=7, seed=11
        )
        second = collect_kde_similarity_samples(
            records, max_negative_samples=7, seed=11
        )

        self.assertEqual(len(first.negative), 7)
        self.assertTrue(np.array_equal(first.negative, second.negative))

    def test_distribution_overlap_uses_explicit_shared_edges(self):
        positive = np.array([0.7, 0.8, 0.9])
        negative = np.array([0.1, 0.2, 0.3])
        edges = shared_bin_edges([positive, negative], bins=8)
        overlap = compute_distribution_overlap(positive, negative, edges)

        self.assertAlmostEqual(overlap.value, 0.0, places=6)
        self.assertEqual(len(overlap.bin_edges), 9)

    def test_triplet_sampling_uses_same_pairs_for_both_models(self):
        records = feature_records()
        distances = sample_triplet_distances(records, records, sample_count=3, seed=7)

        self.assertTrue(np.array_equal(distances["baseline"][0], distances["method"][0]))
        self.assertTrue(np.array_equal(distances["baseline"][1], distances["method"][1]))


if __name__ == "__main__":
    unittest.main()
