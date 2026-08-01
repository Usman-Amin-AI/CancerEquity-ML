import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.models.conformal import create_interval_submission, generate_conformal_intervals


class TestConformalPrediction(unittest.TestCase):
    def test_generate_conformal_intervals_creates_expected_files(self):
        with tempfile.TemporaryDirectory() as tempdir:
            predictions_path = Path(tempdir) / 'predictions.csv'
            calibration_path = Path(tempdir) / 'calibration.csv'
            output_dir = Path(tempdir) / 'reports'

            pd.DataFrame({'mean': [50.0, 60.0, 70.0]}).to_csv(predictions_path, index=False)
            pd.DataFrame(
                {
                    'true': [55.0, 65.0, 72.0, 60.0],
                    'prediction': [50.0, 60.0, 70.0, 62.0],
                }
            ).to_csv(calibration_path, index=False)

            results = generate_conformal_intervals(
                predictions_path,
                calibration_path,
                output_dir,
                confidence=0.9,
            )

            self.assertTrue(Path(results['intervals']).exists())
            self.assertTrue(Path(results['summary']).exists())

            intervals = pd.read_csv(results['intervals'])
            self.assertEqual(len(intervals), 3)
            self.assertTrue('lower_bound' in intervals.columns)
            self.assertTrue('upper_bound' in intervals.columns)
            self.assertTrue((intervals['upper_bound'] >= intervals['lower_bound']).all())

    def test_create_interval_submission_writes_submission_and_report(self):
        with tempfile.TemporaryDirectory() as tempdir:
            template_path = Path(tempdir) / 'template.csv'
            intervals_path = Path(tempdir) / 'intervals.csv'
            output_dir = Path(tempdir) / 'reports'

            pd.DataFrame({'patient_id': [1, 2]}).to_csv(template_path, index=False)
            pd.DataFrame(
                {
                    'prediction': [35.0, 45.0],
                    'lower_bound': [30.0, 40.0],
                    'upper_bound': [40.0, 50.0],
                }
            ).to_csv(intervals_path, index=False)

            results = create_interval_submission(template_path, intervals_path, output_dir)
            self.assertTrue(Path(results['submission_intervals']).exists())
            self.assertTrue(Path(results['interval_report']).exists())

            submission = pd.read_csv(results['submission_intervals'])
            self.assertEqual(submission.loc[0, 'metastatic_diagnosis_period'], 35.0)
            self.assertEqual(submission.loc[1, 'metastatic_diagnosis_period'], 45.0)

            report = pd.read_csv(results['interval_report'])
            self.assertEqual(report.loc[0, 'lower_bound'], 30.0)
            self.assertEqual(report.loc[1, 'upper_bound'], 50.0)


if __name__ == '__main__':
    unittest.main()
