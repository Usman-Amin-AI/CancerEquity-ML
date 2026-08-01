import argparse
import json
import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

try:
    from src.utils import ensure_dir
except ImportError:
    from utils import ensure_dir

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    'patient_race',
    'payer_type',
    'patient_zip3',
    'Region',
    'patient_age',
    'breast_cancer_diagnosis_code',
    'breast_cancer_diagnosis_desc',
    'metastatic_cancer_diagnosis_code',
    'density',
    'married',
    'education_bachelors',
    'farmer',
    'race_white',
    'race_pacific',
    'limited_english',
    'population',
    'age_under_10',
    'age_10_to_19',
    'age_70s',
    'age_over_80',
    'widowed',
    'family_size',
    'income_household_under_5',
    'income_household_5_to_10',
    'income_household_10_to_15',
    'income_household_15_to_20',
    'income_household_20_to_25',
    'income_household_25_to_35',
    'income_household_35_to_50',
    'education_highschool',
    'education_less_highschool',
    'unemployment_rate',
    'race_black',
    'disabled',
    'poverty',
    'commute_time',
    'Average of Jul-13',
    'Average of Jun-14',
    'Average of Jul-14',
    'Average of May-15',
    'Average of Jun-15',
    'Average of Jul-15',
    'Average of May-16',
    'Average of Jun-16',
    'Average of Jul-16',
    'Average of Aug-16',
    'Average of Sep-16',
    'Average of Apr-17',
    'Average of May-17',
    'Average of Jun-17',
    'Average of Jul-17',
    'Average of Aug-17',
    'Average of Sep-17',
    'Average of May-18',
]
TARGET_COLUMN = 'metastatic_diagnosis_period'


def prepare_feature_data(train_df, test_df, output_dir):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    missing = [col for col in FEATURE_COLUMNS if col not in train_df.columns]
    if missing:
        raise KeyError(f"Missing expected feature columns in train data: {missing}")

    X = train_df[FEATURE_COLUMNS].copy()
    y = train_df[TARGET_COLUMN].copy()
    y.name = TARGET_COLUMN
    X_test = test_df[FEATURE_COLUMNS].copy()

    categorical_cols = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    if categorical_cols:
        encoder.fit(X[categorical_cols])
        X_encoded = X.copy()
        X_encoded[categorical_cols] = encoder.transform(X[categorical_cols])
        X_test_encoded = X_test.copy()
        X_test_encoded[categorical_cols] = encoder.transform(X_test[categorical_cols])
    else:
        X_encoded = X
        X_test_encoded = X_test

    train_features_path = output_dir / 'train_features.csv'
    train_target_path = output_dir / 'train_target.csv'
    test_features_path = output_dir / 'test_features.csv'
    train_protected_path = output_dir / 'train_protected.csv'
    test_protected_path = output_dir / 'test_protected.csv'
    metadata_path = output_dir / 'feature_metadata.json'
    encoder_path = output_dir / 'ordinal_encoder.pkl'

    X_encoded.to_csv(train_features_path, index=False)
    y.to_csv(train_target_path, index=False)
    X_test_encoded.to_csv(test_features_path, index=False)

    train_protected = train_df[['patient_race', 'poverty']].copy()
    test_protected = test_df[['patient_race', 'poverty']].copy()
    train_protected.to_csv(train_protected_path, index=False)
    test_protected.to_csv(test_protected_path, index=False)

    train_icd = pd.DataFrame(
        {
            'icd': train_df['breast_cancer_diagnosis_code']
            .astype(str)
            .str.startswith('17')
            .astype(int)
        }
    )
    train_icd_path = output_dir / 'train_icd.csv'
    train_icd.to_csv(train_icd_path, index=False)

    metadata = {
        'feature_columns': FEATURE_COLUMNS,
        'categorical_columns': categorical_cols,
        'target_column': TARGET_COLUMN,
    }
    with open(metadata_path, 'w', encoding='utf-8') as handler:
        json.dump(metadata, handler, indent=2)

    with open(encoder_path, 'wb') as handler:
        pickle.dump(encoder, handler)

    logger.info('Saved train features to %s', train_features_path)
    logger.info('Saved test features to %s', test_features_path)
    logger.info('Saved feature metadata to %s', metadata_path)
    logger.info('Saved ordinal encoder to %s', encoder_path)
    return {
        'train_features': train_features_path,
        'train_target': train_target_path,
        'test_features': test_features_path,
        'metadata': metadata_path,
        'encoder': encoder_path,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Create feature-engineered datasets from preprocessed data')
    parser.add_argument('--input-dir', default='data/processed', help='Directory with preprocessed train.csv and test.csv')
    parser.add_argument('--output-dir', default='data/features', help='Directory to write feature-engineered datasets')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    train_df = pd.read_csv(Path(args.input_dir) / 'train.csv')
    test_df = pd.read_csv(Path(args.input_dir) / 'test.csv')
    prepare_feature_data(train_df, test_df, args.output_dir)


if __name__ == '__main__':
    main()
