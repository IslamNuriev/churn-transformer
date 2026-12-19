import unittest

import numpy as np
import torch
from cohorts import DELAY, HORIZON, Panel, simulate, split
from models import backtest, train
from run import score


class ChurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.panel = simulate(8, size=48)

    def test_reproducibility(self):
        other = simulate(8, size=48)
        np.testing.assert_array_equal(self.panel.history, other.history)
        np.testing.assert_array_equal(self.panel.churn, other.churn)

    def test_embargo(self):
        p = self.panel
        idx, val = split(p, 18)
        self.assertTrue(np.all(p.as_of[idx] + HORIZON + DELAY <= 18))
        self.assertEqual(p.as_of[idx].max(), 12)
        self.assertTrue(np.all(p.as_of[val] == 18))
        with self.assertRaises(ValueError):
            split(p, 3)

    def test_training_statistics_only(self):
        p = self.panel
        idx, _ = split(p, 21)
        model = train(p.history[idx], p.churn[idx], 7, epochs=1)
        np.testing.assert_allclose(model.scaler.mean_, p.history[idx].mean((0, 1)), rtol=1e-6)

    def test_unavailable_labels_cannot_change_predictions(self):
        p = self.panel
        idx, predicted, audit = backtest(p, epochs=1)
        changed = p.churn.copy()
        changed[p.as_of + HORIZON + DELAY > p.as_of.max()] ^= 1
        _, alternative, _ = backtest(Panel(p.history, changed, p.as_of), epochs=1)
        self.assertEqual(len(audit), 5)
        self.assertTrue(all(f["latest_label_available"] <= f["score_month"] for f in audit))
        for key, probs in predicted.items():
            self.assertEqual(len(probs), len(idx))
            self.assertTrue(np.all((probs >= 0) & (probs <= 1)))
            np.testing.assert_allclose(probs, alternative[key], atol=1e-7)

    def test_perfect_ranking(self):
        y = np.array([0] * 8 + [1, 1])
        metrics = score(y, y.astype(float))
        self.assertEqual(metrics["recall_at_10pct"], 0.5)
        self.assertEqual(metrics["brier"], 0)
        self.assertEqual(metrics["average_precision"], 1)
