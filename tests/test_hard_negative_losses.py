import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from saita.training.hard_negative_losses import (
    HardNegativeContrastiveLoss,
    HardNegativeMarginLoss,
    build_hard_negative_mask,
)


class HardNegativeLossTest(unittest.TestCase):
    def test_hard_negative_selection_handles_small_batches(self):
        image = torch.eye(2)
        text = torch.eye(2)
        mask = build_hard_negative_mask(image, text, topk=3)

        self.assertEqual(mask.diagonal().sum().item(), 0)
        self.assertEqual(mask.sum(dim=1).tolist(), [1, 1])

    def test_hard_negative_selection_handles_single_sample(self):
        features = torch.ones(1, 4)
        mask = build_hard_negative_mask(features, features, topk=3)

        self.assertEqual(mask.sum().item(), 0)

    def test_margin_loss_is_zero_when_positive_exceeds_negative(self):
        image = torch.eye(2)
        text = torch.eye(2)
        mask = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        loss = HardNegativeMarginLoss(margin=0.3)(image, text, mask)

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_weighted_contrastive_loss_backpropagates(self):
        image = torch.randn(4, 8, requires_grad=True)
        text = torch.randn(4, 8, requires_grad=True)
        mask = build_hard_negative_mask(image.detach(), text.detach(), topk=2)
        loss = HardNegativeContrastiveLoss()(image, text, mask)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(image.grad)
        self.assertIsNotNone(text.grad)


if __name__ == "__main__":
    unittest.main()
