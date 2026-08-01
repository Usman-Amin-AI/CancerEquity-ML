import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.utils import ensure_dir
except ImportError:
    from utils import ensure_dir

logger = logging.getLogger(__name__)

CODE_MAPPING = {
    '1749': 'C50919',
    '1744': 'C50419',
    '1741': 'C50119',
    '1748': 'C50819',
    '1743': 'C50319',
    '1742': 'C50219',
    '19881': 'C7981',
    '1759': 'C50929',
}

MALE_CODE_FIXES = {
    'C50122': 'C50112',
    'C50221': 'C50211',
    'C50421': 'C50411',
    'C509': 'C5091',
    'C50922': 'C50912',
}

DROP_COLUMNS = [
    'metastatic_first_novel_treatment',
    'metastatic_first_novel_treatment_type',
    'patient_gender',
]


def mixed_imputation(df, group_col):
    """Impute missing values using group-level mean/mode and a global fallback."""
    df = df.copy()

    for column in df.columns:
        if column == group_col:
            continue

        if pd.api.types.is_numeric_dtype(df[column]):
            group_mean = df.groupby(group_col)[column].transform('mean')
            df[column] = df[column].fillna(group_mean)
            df[column] = df[column].fillna(df[column].mean())
        else:
            grouping = df.groupby(group_col)[column].apply(
                lambda values: values.mode().iloc[0] if not values.mode().empty else np.nan
            )
            df[column] = df[column].fillna(df[group_col].map(grouping))
            if df[column].isna().any():
                fallback = df[column].mode()
                fallback_value = fallback.iloc[0] if not fallback.empty else np.nan
                df[column] = df[column].fillna(fallback_value)

    return df


def normalize_zip_state(df):
    df = df.copy()
    df['patient_state'] = np.where(
        df['patient_zip3'] == 630,
        'MO',
        np.where(df['patient_zip3'] == 864, 'AZ', df['patient_state']),
    )
    return df


def recode_diagnosis_codes(df):
    df = df.copy()
    if 'breast_cancer_diagnosis_code' in df.columns:
        df['breast_cancer_diagnosis_code'] = df['breast_cancer_diagnosis_code'].replace(CODE_MAPPING)
        df['breast_cancer_diagnosis_code'] = df['breast_cancer_diagnosis_code'].replace(MALE_CODE_FIXES)
    return df


def build_population_features(df):
    pop_cols = df.loc[:, 'population':'veteran'].columns.to_list()
    df_pop = (
        df[['patient_zip3', 'patient_state'] + pop_cols]
        .drop_duplicates()
        .sort_values(by='patient_zip3')
        .reset_index(drop=True)
    )
    df_pop = mixed_imputation(df_pop, group_col='patient_zip3')
    df_pop = mixed_imputation(df_pop, group_col='patient_state')
    return df_pop, pop_cols


def build_average_features(df, avg_cols=None):
    if avg_cols is None:
        avg_cols = [col for col in df.columns if col.startswith('Average')]

    df_avg = (
        df[['patient_zip3', 'patient_state'] + avg_cols]
        .drop_duplicates()
        .sort_values(by='patient_zip3')
        .reset_index(drop=True)
    )

    df_avg_melt = pd.melt(df_avg, id_vars=['patient_zip3', 'patient_state'])
    df_avg_melt['month'] = pd.to_datetime(
        df_avg_melt['variable'].str[-6:], format='%b-%y', errors='coerce'
    )
    df_avg_melt.sort_values(by=['patient_zip3', 'patient_state', 'month'], inplace=True)
    df_avg_melt['value'] = (
        df_avg_melt.groupby(['patient_zip3', 'patient_state'])['value']
        .ffill()
        .bfill()
    )

    df_avgs = (
        df_avg_melt.drop(columns=['month'])
        .pivot(index=['patient_zip3', 'patient_state'], columns='variable', values='value')
        .reset_index()
    )
    df_avgs = df_avgs[['patient_zip3', 'patient_state'] + avg_cols]
    return df_avgs, avg_cols


def derive_new_features(df):
    df = df.copy()
    df['age_group'] = pd.cut(
        df['patient_age'],
        right=False,
        bins=[0, 30, 40, 50, 60, 70, 80, 90, np.inf],
        labels=list(range(8)),
    ).astype(int)
    df['icd_9'] = df['breast_cancer_diagnosis_code'].astype(str).str.startswith('17').astype(int)
    df['bmi_missing'] = df['bmi'].isna().astype(int)
    df['bmi_recoded'] = np.where(
        df['bmi'].isna(),
        0,
        np.where(
            df['bmi'] < 18.5,
            1,
            np.where(df['bmi'] < 25, 2, np.where(df['bmi'] < 30, 3, 4)),
        ),
    )
    return df


def preprocess_train(train):
    train = train.copy()
    train = train.drop(columns=DROP_COLUMNS, errors='ignore')
    train = normalize_zip_state(train)
    train = recode_diagnosis_codes(train)
    train.loc[train.patient_id == 441322, train.loc[:, 'population':'veteran'].columns] = (
        train.loc[train.patient_id == 982003, train.loc[:, 'population':'veteran'].columns].values
    )
    train.loc[train.patient_id == 271422, train.loc[:, 'population':'veteran'].columns] = (
        train.loc[train.patient_id == 271245, train.loc[:, 'population':'veteran'].columns].values
    )
    train.loc[train.patient_id == 714510, train.loc[:, 'population':'veteran'].columns] = (
        train.loc[train.patient_id == 636245, train.loc[:, 'population':'veteran'].columns].values
    )

    df_pop, pop_cols = build_population_features(train)
    df_avgs, avg_cols = build_average_features(train)
    df_full = (
        train.drop(columns=pop_cols + avg_cols, errors='ignore')
        .merge(df_pop, how='left', on=['patient_zip3', 'patient_state'])
        .merge(df_avgs, how='left', on=['patient_zip3', 'patient_state'])
    )

    df_full['payer_type'] = mixed_imputation(
        mixed_imputation(
            df_full[['patient_zip3', 'patient_state', 'payer_type']],
            group_col='patient_zip3',
        ),
        group_col='patient_state',
    )['payer_type'].values

    df_full['patient_race'] = mixed_imputation(
        mixed_imputation(
            df_full[['patient_zip3', 'patient_state', 'patient_race']],
            group_col='patient_zip3',
        ),
        group_col='patient_state',
    )['patient_race'].values

    df_full = derive_new_features(df_full)
    payer_zip = (
        df_full.groupby('patient_zip3')['payer_type']
        .agg(lambda values: values.value_counts().index[0])
        .to_dict()
    )

    return df_full, avg_cols, payer_zip


def preprocess_test(test, avg_cols, payer_zip):
    test = test.copy()
    test = test.drop(columns=DROP_COLUMNS, errors='ignore')
    test = normalize_zip_state(test)
    test = recode_diagnosis_codes(test)
    test['payer_type'] = test['payer_type'].astype(object)

    df_avg, _ = build_average_features(test, avg_cols=avg_cols)
    df_test_full = test.drop(columns=avg_cols, errors='ignore').merge(
        df_avg, how='left', on=['patient_zip3', 'patient_state']
    )

    df_test_full = derive_new_features(df_test_full)
    df_test_full['payer_type'] = (
        df_test_full['payer_type']
        .fillna(df_test_full['patient_zip3'].map(payer_zip))
        .fillna('COMMERCIAL')
    )
    return df_test_full


def save_preprocessed(train_df, test_df, output_dir):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    train_path = output_dir / 'train.csv'
    test_path = output_dir / 'test.csv'
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    logger.info('Saved preprocessed train data to %s', train_path)
    logger.info('Saved preprocessed test data to %s', test_path)
    return train_path, test_path


def parse_args():
    parser = argparse.ArgumentParser(description='Preprocess raw data for feature engineering')
    parser.add_argument('--input-dir', default='data/raw', help='Directory with raw train.csv and test.csv')
    parser.add_argument('--output-dir', default='data/processed', help='Directory to write preprocessed data')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    raw_dir = Path(args.input_dir)
    train_path = raw_dir / 'train.csv'
    test_path = raw_dir / 'test.csv'
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError('Expected train.csv and test.csv in the input directory')
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    train_processed, avg_cols, payer_zip = preprocess_train(train_df)
    test_processed = preprocess_test(test_df, avg_cols=avg_cols, payer_zip=payer_zip)
    save_preprocessed(train_processed, test_processed, args.output_dir)


if __name__ == '__main__':
    main()
