"""Unit tests for pair_loss.py (synthetic logits only, no model/accelerator required)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from pair_loss import answer_scores, paired_loss


class Checks(unittest.TestCase):
    def test_mask_and_shift(self):
        labels = torch.tensor([
            [-100, -100, 1, 2, -100],
            [-100, -100, 0, -100, -100],
            [-100, -100, 1, 2, -100],
            [-100, -100, 0, -100, -100],
        ])
        torch.manual_seed(156)
        logits = torch.randn(4, 5, 3, requires_grad=True)
        s = answer_scores(logits, labels)
        gold = logits.log_softmax(-1)
        expected = torch.stack([(gold[i, 1, 1] + gold[i, 2, 2]) / 2 if i % 2 == 0 else gold[i, 1, 0] for i in range(4)])
        torch.testing.assert_close(s.flatten(), expected)
        s.sum().backward()
        self.assertTrue((logits.grad[:, [0, 3, 4]] == 0).all())
        self.assertTrue((logits.grad[[1, 3], 2] == 0).all())

    def test_gradient_and_symmetry(self):
        s = torch.tensor([[[-0.2, -0.8], [-1.0, -0.1]], [[-0.4, -0.1], [-0.6, -0.2]]], requires_grad=True)
        loss, d = paired_loss(s)
        self.assertEqual(d["both_preferred"].item(), 0.5)
        loss.backward()
        self.assertTrue((s.grad[:, (0, 1), (0, 1)] < 0).all())
        self.assertTrue((s.grad[:, (0, 1), (1, 0)] > 0).all())
        torch.testing.assert_close(loss, paired_loss(s.flip(1, 2))[0])

    def test_control(self):
        s = torch.tensor([[[-0.5, -0.4], [-0.7, -0.3]]], requires_grad=True)
        loss, _ = paired_loss(s, weight=0)
        self.assertAlmostEqual(loss.item(), 0.4, 6)
        loss.backward()
        self.assertTrue((s.grad[:, (0, 1), (1, 0)] == 0).all())

    def test_one_side_failure(self):
        s = torch.tensor([[[-0.01, -20.0], [-0.1, -0.2]]])
        loss, d = paired_loss(s)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(d["both_preferred"].item(), 0)

    def test_reject_bad_inputs(self):
        for s in [torch.ones(2, 2), torch.ones(0, 2, 2), torch.ones(1, 2, 2) * float("nan")]:
            with self.assertRaises(ValueError):
                paired_loss(s)
        with self.assertRaises(ValueError):
            answer_scores(torch.zeros(4, 2, 3), torch.full((4, 2), -100))
        with self.assertRaises(ValueError):
            answer_scores(torch.zeros(4, 2, 3), torch.zeros(4, 2, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
