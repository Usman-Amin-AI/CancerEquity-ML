import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.feature_engineer import prepare_feature_data
from src.data.preprocess import mixed_imputation, preprocess_test, preprocess_train
from src.models.evaluate import create_submission

try:
    from src.models.automl import fit_automl_baseline
except ImportError:
    fit_automl_baseline = None


class TestPipelineComponents(unittest.TestCase):
    def test_mixed_imputation_numeric_and_categorical(self):
        df = pd.DataFrame(
            {
                'group': ['A', 'A', 'B', 'B'],
                'numeric': [1.0, None, 10.0, None],
                'category': ['x', None, 'y', None],
            }
        )

        filled = mixed_imputation(df, group_col='group')
        self.assertEqual(filled.loc[1, 'numeric'], 1.0)
        self.assertEqual(filled.loc[1, 'category'], 'x')
        self.assertEqual(filled.loc[3, 'numeric'], 10.0)
        self.assertEqual(filled.loc[3, 'category'], 'y')

    def _build_sample_raw_data(self):
        base = {
            'patient_id': [1, 2],
            'patient_race': ['WHITE', 'BLACK'],
            'payer_type': ['COMMERCIAL', 'MEDICAID'],
            'patient_state': ['CA', 'NY'],
            'patient_zip3': [900, 100],
            'Region': ['West', 'Northeast'],
            'Division': ['Pacific', 'Middle Atlantic'],
            'patient_age': [55, 45],
            'bmi': [22.0, 30.5],
            'breast_cancer_diagnosis_code': ['1749', '1759'],
            'breast_cancer_diagnosis_desc': ['IDC', 'ILC'],
            'metastatic_cancer_diagnosis_code': ['C7981', 'C7981'],
            'metastatic_first_novel_treatment': ['A', 'B'],
            'metastatic_first_novel_treatment_type': ['Type1', 'Type2'],
            'patient_gender': ['F', 'F'],
            'metastatic_diagnosis_period': [30.0, 45.0],
        }

        pop_cols = [
            'population', 'density', 'age_median', 'age_under_10', 'age_10_to_19',
            'age_20s', 'age_30s', 'age_40s', 'age_50s', 'age_60s', 'age_70s', 'age_over_80',
            'male', 'female', 'married', 'divorced', 'never_married', 'widowed',
            'family_size', 'family_dual_income', 'income_household_median',
            'income_household_under_5', 'income_household_5_to_10', 'income_household_10_to_15',
            'income_household_15_to_20', 'income_household_20_to_25', 'income_household_25_to_35',
            'income_household_35_to_50', 'income_household_50_to_75', 'income_household_75_to_100',
            'income_household_100_to_150', 'income_household_150_over', 'income_household_six_figure',
            'income_individual_median', 'home_ownership', 'housing_units', 'home_value',
            'rent_median', 'rent_burden', 'education_less_highschool', 'education_highschool',
            'education_some_college', 'education_bachelors', 'education_graduate',
            'education_college_or_above', 'education_stem_degree', 'labor_force_participation',
            'unemployment_rate', 'self_employed', 'farmer', 'race_white', 'race_black',
            'race_asian', 'race_native', 'race_pacific', 'race_other', 'race_multiple',
            'hispanic', 'disabled', 'poverty', 'limited_english', 'commute_time',
            'health_uninsured', 'veteran',
        ]
        avg_cols = [
            'Average of Jan-13', 'Average of Feb-13', 'Average of Mar-13', 'Average of Apr-13',
            'Average of May-13', 'Average of Jun-13', 'Average of Jul-13', 'Average of Aug-13',
            'Average of Sep-13', 'Average of Oct-13', 'Average of Nov-13', 'Average of Dec-13',
            'Average of Jan-14', 'Average of Feb-14', 'Average of Mar-14', 'Average of Apr-14',
            'Average of May-14', 'Average of Jun-14', 'Average of Jul-14', 'Average of Aug-14',
            'Average of Sep-14', 'Average of Oct-14', 'Average of Nov-14', 'Average of Dec-14',
            'Average of Jan-15', 'Average of Feb-15', 'Average of Mar-15', 'Average of Apr-15',
            'Average of May-15', 'Average of Jun-15', 'Average of Jul-15', 'Average of Aug-15',
            'Average of Sep-15', 'Average of Oct-15', 'Average of Nov-15', 'Average of Dec-15',
            'Average of Jan-16', 'Average of Feb-16', 'Average of Mar-16', 'Average of Apr-16',
            'Average of May-16', 'Average of Jun-16', 'Average of Jul-16', 'Average of Aug-16',
            'Average of Sep-16', 'Average of Oct-16', 'Average of Nov-16', 'Average of Dec-16',
            'Average of Jan-17', 'Average of Feb-17', 'Average of Mar-17', 'Average of Apr-17',
            'Average of May-17', 'Average of Jun-17', 'Average of Jul-17', 'Average of Aug-17',
            'Average of Sep-17', 'Average of Oct-17', 'Average of Nov-17', 'Average of Dec-17',
            'Average of Jan-18', 'Average of Feb-18', 'Average of Mar-18', 'Average of Apr-18',
            'Average of May-18',
        ]
        for col in pop_cols:
            base[col] = [1.0, 2.0]
        for col in avg_cols:
            base[col] = [60.0, 55.0]
        return pd.DataFrame(base)

    def test_preprocess_train_and_test_applies_feature_construction(self):
        train = self._build_sample_raw_data()
        test = train.drop(columns=['metastatic_diagnosis_period']).copy()
        test['patient_id'] = [3, 4]
        test.loc[1, 'patient_zip3'] = 999
        test.loc[1, 'payer_type'] = None

        train_processed, avg_cols, payer_zip = preprocess_train(train)
        self.assertIn('age_group', train_processed.columns)
        self.assertIn('icd_9', train_processed.columns)
        self.assertTrue(train_processed['payer_type'].notna().all())
        self.assertIn('Average of Jul-13', avg_cols)

        test_processed = preprocess_test(test, avg_cols=avg_cols, payer_zip=payer_zip)
        self.assertIn('age_group', test_processed.columns)
        self.assertEqual(test_processed.loc[1, 'payer_type'], 'COMMERCIAL')

    def test_feature_engineer_saves_files(self):
        train = self._build_sample_raw_data()
        train_processed, avg_cols, payer_zip = preprocess_train(train)
        test = train.drop(columns=['metastatic_diagnosis_period']).copy()
        test['patient_id'] = [3, 4]
        test.loc[:, 'payer_type'] = ['COMMERCIAL', None]
        test_processed = preprocess_test(test, avg_cols=avg_cols, payer_zip=payer_zip)

        with tempfile.TemporaryDirectory() as tempdir:
            outputs = prepare_feature_data(train_processed, test_processed, tempdir)
            self.assertTrue(Path(outputs['train_features']).exists())
            self.assertTrue(Path(outputs['train_target']).exists())
            self.assertTrue(Path(outputs['test_features']).exists())
            self.assertTrue(Path(tempdir, 'train_icd.csv').exists())

            loaded = pd.read_csv(outputs['train_features'])
            self.assertEqual(loaded.shape[0], train_processed.shape[0])
            self.assertIn('patient_race', loaded.columns)

    def test_automl_baseline_saves_artifacts(self):
        if fit_automl_baseline is None:
            self.skipTest('FLAML is not installed; skipping AutoML integration test')

        train = self._build_sample_raw_data()
        train = pd.concat([train, train, train, train], ignore_index=True)
        train_processed, avg_cols, payer_zip = preprocess_train(train)
        test = train.drop(columns=['metastatic_diagnosis_period']).copy()
        test['patient_id'] = [7, 8, 9, 10, 11, 12, 13, 14]
        test.loc[:, 'payer_type'] = ['COMMERCIAL', None, 'MEDICAID', 'COMMERCIAL', 'MEDICAID', 'COMMERCIAL', 'MEDICAID', 'COMMERCIAL']
        test_processed = preprocess_test(test, avg_cols=avg_cols, payer_zip=payer_zip)

        with tempfile.TemporaryDirectory() as tempdir:
            outputs = prepare_feature_data(train_processed, test_processed, tempdir)
            results = fit_automl_baseline(
                tempdir,
                tempdir,
                seed=0,
                time_budget=20,
                metric='rmse',
                n_jobs=1,
                test_size=0.25,
            )
            self.assertTrue(Path(results['model']).exists())
            self.assertTrue(Path(results['predictions']).exists())
            self.assertTrue(Path(results['summary']).exists())

    def test_create_submission_writes_csv(self):
        with tempfile.TemporaryDirectory() as tempdir:
            template = pd.DataFrame({'patient_id': [1, 2], 'metastatic_diagnosis_period': [0.0, 0.0]})
            template_path = Path(tempdir) / 'template.csv'
            template.to_csv(template_path, index=False)

            predictions = pd.DataFrame({'mean': [10.0, 20.0]})
            predictions_path = Path(tempdir) / 'predictions.csv'
            predictions.to_csv(predictions_path, index=False)

            result = create_submission(template_path, predictions_path, Path(tempdir) / 'out')
            submission = pd.read_csv(result['submission'])
            self.assertEqual(submission.loc[0, 'metastatic_diagnosis_period'], 10.0)
            self.assertEqual(submission.loc[1, 'metastatic_diagnosis_period'], 20.0)


if __name__ == '__main__':
    unittest.main()
