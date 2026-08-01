import unittest

import numpy as np

from src.models.fairness import (
    compute_fairness_metrics,
    compute_sample_weights,
    require_aif360,
)


class TestFairnessFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            require_aif360()
        except ImportError:
            raise unittest.SkipTest('AIF360 is not installed; skip fairness integration tests')

    def test_compute_sample_weights_values_are_positive(self):
        y = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        protected = ['WHITE', 'BLACK', 'WHITE', 'WHITE', 'BLACK', 'BLACK']
        weights = compute_sample_weights(y, protected, privileged_values='WHITE')
        self.assertEqual(len(weights), len(y))
        self.assertTrue(np.all(weights > 0.0))
        self.assertEqual(weights.dtype, np.float64)

    def test_compute_fairness_metrics_for_race(self):
        y_true = [10.0, 5.0, 20.0, 2.0, 15.0, 1.0]
        y_pred = [9.0, 6.0, 21.0, 3.0, 14.0, 2.0]
        protected = ['WHITE', 'BLACK', 'WHITE', 'BLACK', 'BLACK', 'WHITE']
        metrics = compute_fairness_metrics(y_true, y_pred, protected, privileged_values='WHITE')
        self.assertIn('disparate_impact', metrics)
        self.assertIn('statistical_parity_difference', metrics)
        self.assertIn('average_odds_difference', metrics)

    def test_compute_fairness_metrics_for_poverty_threshold(self):
        y_true = [1.0, 2.0, 3.0, 4.0]
        y_pred = [1.0, 2.0, 3.0, 4.0]
        poverty = [30.0, 20.0, 10.0, 40.0]
        metrics = compute_fairness_metrics(
            y_true,
            y_pred,
            poverty,
            privileged_values=None,
            protected_threshold=25.0,
        )
        self.assertEqual(metrics['protected_threshold'], 25.0)
        self.assertIsNotNone(metrics['label_threshold'])


if __name__ == '__main__':
    unittest.main()
