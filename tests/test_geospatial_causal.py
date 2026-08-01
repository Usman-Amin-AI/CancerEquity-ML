import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.models.geospatial import aggregate_zip3_metrics

from src.models import causal

try:
    from src.models.causal import run_causal_analysis
except ImportError:
    run_causal_analysis = None


class TestGeospatialAndCausalAnalysis(unittest.TestCase):
    def test_aggregate_zip3_metrics_generates_csv_and_summary(self):
        with tempfile.TemporaryDirectory() as tempdir:
            features_dir = Path(tempdir) / 'features'
            models_dir = Path(tempdir) / 'models'
            reports_dir = Path(tempdir) / 'reports'
            features_dir.mkdir(parents=True)
            models_dir.mkdir(parents=True)
            reports_dir.mkdir(parents=True)

            train_features = pd.DataFrame(
                {
                    'patient_zip3': [100, 100, 200],
                    'poverty': [0.2, 0.1, 0.3],
                    'patient_age': [45, 50, 35],
                }
            )
            train_target = pd.DataFrame({'metastatic_diagnosis_period': [30.0, 40.0, 20.0]})
            test_features = pd.DataFrame(
                {
                    'patient_zip3': [100, 200],
                    'poverty': [0.15, 0.25],
                    'patient_age': [48, 38],
                }
            )
            predictions = pd.DataFrame({'mean': [35.0, 25.0]})

            train_features.to_csv(features_dir / 'train_features.csv', index=False)
            train_target.to_csv(features_dir / 'train_target.csv', index=False)
            test_features.to_csv(features_dir / 'test_features.csv', index=False)
            predictions.to_csv(models_dir / 'test_preds_combined.csv', index=False)

            results = aggregate_zip3_metrics(
                str(features_dir),
                str(models_dir / 'test_preds_combined.csv'),
                str(reports_dir),
            )

            self.assertTrue(Path(results['csv']).exists())
            self.assertTrue(Path(results['summary']).exists())
            aggregated = pd.read_csv(results['csv'])
            self.assertEqual(set(aggregated['patient_zip3']), {100, 200})
            self.assertTrue('predicted_delay_mean' in aggregated.columns)

    def test_run_causal_analysis_generates_summary(self):
        if causal.CausalModel is None or run_causal_analysis is None:
            self.skipTest('DoWhy is not installed; skipping causal analysis test')

        with tempfile.TemporaryDirectory() as tempdir:
            features_dir = Path(tempdir) / 'features'
            reports_dir = Path(tempdir) / 'reports'
            features_dir.mkdir(parents=True)
            reports_dir.mkdir(parents=True)

            train_features = pd.DataFrame(
                {
                    'poverty': [0.1, 0.4, 0.2, 0.5],
                    'patient_age': [45, 60, 50, 40],
                    'patient_zip3': [100, 100, 200, 200],
                }
            )
            train_target = pd.DataFrame({'metastatic_diagnosis_period': [20.0, 50.0, 30.0, 60.0]})
            train_features.to_csv(features_dir / 'train_features.csv', index=False)
            train_target.to_csv(features_dir / 'train_target.csv', index=False)

            results = run_causal_analysis(
                str(features_dir),
                str(reports_dir),
                treatment='poverty',
                outcome='metastatic_diagnosis_period',
                common_causes=['patient_age'],
            )

            self.assertTrue(Path(results['summary']).exists())
            summary = pd.read_json(results['summary'])
            self.assertEqual(summary['treatment'], 'poverty')
            self.assertEqual(summary['outcome'], 'metastatic_diagnosis_period')


if __name__ == '__main__':
    unittest.main()
