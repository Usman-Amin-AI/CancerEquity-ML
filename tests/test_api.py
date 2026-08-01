import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import OrdinalEncoder

from src.api import (
    compute_conformal_interval,
    explain_feature_contributions,
    load_model_resources,
    prepare_patient_features,
    predict_patient,
)


class TestClinicalDecisionSupportAPI(unittest.TestCase):
    def test_prepare_patient_features_missing_required_input(self):
        metadata = {
            'feature_columns': ['patient_race', 'payer_type', 'patient_age'],
            'categorical_columns': ['patient_race', 'payer_type'],
        }
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        encoder.fit([['WHITE', 'COMMERCIAL'], ['BLACK', 'MEDICAID']])

        with self.assertRaises(ValueError):
            prepare_patient_features(
                {'patient_race': 'WHITE', 'patient_age': 55.0},
                metadata,
                encoder,
            )

    def test_predict_patient_uses_conformal_interval_and_contributions(self):
        with tempfile.TemporaryDirectory() as tempdir:
            temp_path = Path(tempdir)
            metadata = {
                'feature_columns': ['patient_race', 'payer_type', 'patient_age', 'poverty'],
                'categorical_columns': ['patient_race', 'payer_type'],
            }
            metadata_path = temp_path / 'feature_metadata.json'
            metadata_path.write_text(json.dumps(metadata), encoding='utf-8')

            encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
            encoder.fit([
                ['WHITE', 'COMMERCIAL'],
                ['BLACK', 'MEDICAID'],
            ])
            encoder_path = temp_path / 'ordinal_encoder.pkl'
            with open(encoder_path, 'wb') as handler:
                pickle.dump(encoder, handler)

            # Build a simple regression model on encoded features
            training_features = pd.DataFrame(
                {
                    'patient_race': [0, 1, 0, 1],
                    'payer_type': [0, 1, 0, 1],
                    'patient_age': [50.0, 60.0, 40.0, 30.0],
                    'poverty': [0.2, 0.6, 0.1, 0.8],
                }
            )
            target = np.array([20.0, 40.0, 10.0, 60.0])
            model = RidgeCV().fit(training_features, target)
            model_path = temp_path / 'stacking_model.pkl'
            with open(model_path, 'wb') as handler:
                pickle.dump(model, handler)

            calibration = pd.DataFrame(
                {
                    'true': [20.0, 40.0, 10.0, 60.0],
                    'prediction': [18.0, 45.0, 12.0, 58.0],
                }
            )
            calibration_path = temp_path / 'conformal_calibration.csv'
            calibration.to_csv(calibration_path, index=False)

            background_path = temp_path / 'train_features.csv'
            training_features.to_csv(background_path, index=False)

            resources = load_model_resources(
                model_path=model_path,
                encoder_path=encoder_path,
                metadata_path=metadata_path,
                calibration_path=calibration_path,
                fairness_path=temp_path / 'fairness_metrics.json',
                background_path=background_path,
            )

            result = predict_patient(
                {
                    'patient_race': 'WHITE',
                    'payer_type': 'COMMERCIAL',
                    'patient_age': 55.0,
                    'poverty': 0.25,
                },
                resources,
                confidence=0.9,
                top_n=2,
                include_fairness=False,
                include_contributions=True,
            )

            self.assertIn('prediction', result)
            self.assertIn('prediction_interval', result)
            self.assertIsNotNone(result['prediction_interval'])
            self.assertTrue(len(result['top_contributing_factors']) <= 2)
            self.assertEqual(result['confidence'], 0.9)

    def test_compute_conformal_interval_requires_valid_confidence(self):
        calibration = pd.DataFrame({'true': [10.0], 'prediction': [8.0]})
        with self.assertRaises(ValueError):
            compute_conformal_interval(12.0, calibration, confidence=0)


if __name__ == '__main__':
    unittest.main()
