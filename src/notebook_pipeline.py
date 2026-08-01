import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import (
    DecisionTreeRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBRegressor

logger = logging.getLogger(__name__)

TARGET_COLUMN = 'metastatic_diagnosis_period'
DROP_COLUMNS = [
    'metastatic_first_novel_treatment',
    'metastatic_first_novel_treatment_type',
    'patient_gender',
]
BREAST_CODE_REPLACEMENTS = {
    '1749': 'C50919',
    '1744': 'C50419',
    '1741': 'C50119',
    '1748': 'C50819',
    '1743': 'C50319',
    '1742': 'C50219',
    '19881': 'C7981',
    '1759': 'C50929',
}
TEST_BREAST_CODE_REPLACEMENTS = {'C5021': 'C50219'}
ZIP_STATE_FIXES = {630: 'MO', 864: 'AZ'}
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
    'patient_state',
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
    'education_less_highschool',
    'education_highschool',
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
CATEGORICAL_COLUMNS = [
    'patient_race',
    'payer_type',
    'patient_state',
    'Region',
    'Division',
    'breast_cancer_diagnosis_code',
    'metastatic_cancer_diagnosis_code',
]


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mixed_imputation(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    df = df.copy()
    for column in df.columns:
        if column == group_col:
            continue

        if pd.api.types.is_numeric_dtype(df[column]):
            group_means = df.groupby(group_col)[column].mean()
            df[column] = df[column].fillna(df[group_col].map(group_means))
        else:
            group_modes = df.groupby(group_col)[column].apply(
                lambda values: values.mode().iloc[0] if not values.mode().empty else np.nan
            )
            df[column] = df[column].fillna(df[group_col].map(group_modes))

    return df


def fix_zip_state(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['patient_state'] = df['patient_zip3'].map(ZIP_STATE_FIXES).fillna(df['patient_state'])
    return df


def normalize_code_columns(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    if 'breast_cancer_diagnosis_code' in df.columns:
        df['breast_cancer_diagnosis_code'] = df['breast_cancer_diagnosis_code'].replace(mapping)
    return df


def get_population_columns(df: pd.DataFrame) -> List[str]:
    return df.loc[:, 'population':'veteran'].columns.to_list()


def build_weather_aggregates(df: pd.DataFrame, avg_cols: List[str]) -> pd.DataFrame:
    df_avg = (
        df[['patient_zip3', 'patient_state'] + avg_cols]
        .drop_duplicates()
        .sort_values(by=['patient_zip3'])
        .reset_index(drop=True)
    )

    df_avg_melt = pd.melt(df_avg, id_vars=['patient_zip3', 'patient_state'])
    df_avg_melt['month'] = df_avg_melt['variable'].str[-6:]
    df_avg_melt['month'] = pd.to_datetime(df_avg_melt['month'], format='%b-%y', errors='coerce')
    df_avg_melt.sort_values(by=['patient_zip3', 'patient_state', 'month'], inplace=True)
    df_avg_melt['value'] = df_avg_melt.groupby(['patient_zip3', 'patient_state'])['value'].ffill()
    df_avg_melt['value'] = df_avg_melt.groupby(['patient_zip3', 'patient_state'])['value'].bfill()

    df_avgs = (
        df_avg_melt.drop(columns=['month'])
        .pivot(index=['patient_zip3', 'patient_state'], columns='variable', values='value')
        .reset_index()
    )
    df_avgs = df_avgs[['patient_zip3', 'patient_state'] + avg_cols]
    return df_avgs


def create_feature_matrix(df: pd.DataFrame, df_pop: pd.DataFrame, df_avgs: pd.DataFrame) -> pd.DataFrame:
    features = df.drop(columns=get_population_columns(df) + [col for col in df.columns if col.startswith('Average')], errors='ignore')
    features = features.merge(df_pop, how='left', on=['patient_zip3', 'patient_state'])
    features = features.merge(df_avgs, how='left', on=['patient_zip3', 'patient_state'])

    features['payer_type'] = mixed_imputation(
        mixed_imputation(
            features[['patient_zip3', 'patient_state', 'payer_type']],
            group_col='patient_zip3',
        ),
        group_col='patient_state',
    )['payer_type'].values

    features['patient_race'] = mixed_imputation(
        mixed_imputation(
            features[['patient_zip3', 'patient_state', 'patient_race']],
            group_col='patient_zip3',
        ),
        group_col='patient_state',
    )['patient_race'].values

    features['age_group'] = pd.cut(
        features['patient_age'],
        right=False,
        bins=[0, 30, 40, 50, 60, 70, 80, 90, np.inf],
        labels=list(range(8)),
    ).astype(int)
    features['icd_9'] = features['breast_cancer_diagnosis_code'].astype(str).str.startswith('17').astype(int)
    features['bmi_missing'] = features['bmi'].isna().astype(int)
    features['bmi_recoded'] = np.where(
        features['bmi'].isna(),
        0,
        np.where(
            features['bmi'] < 18.5,
            1,
            np.where(
                features['bmi'] < 25,
                2,
                np.where(features['bmi'] < 30, 3, 4),
            ),
        ),
    )

    features.columns = features.columns.str.replace(' ', '_', regex=False).str.replace('-', '', regex=False)
    return features


def prepare_train_test_data(
    train_path: Path,
    test_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], Dict[int, str]]:
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train = train.copy()
    test = test.copy()

    train = train.drop(columns=[col for col in DROP_COLUMNS if col in train.columns], errors='ignore')
    test = test.drop(columns=[col for col in DROP_COLUMNS if col in test.columns], errors='ignore')

    train = normalize_code_columns(train, BREAST_CODE_REPLACEMENTS)
    train = fix_zip_state(train)
    train['breast_cancer_diagnosis_code'] = train['breast_cancer_diagnosis_code'].replace(BREAST_CODE_REPLACEMENTS)
    test = normalize_code_columns(test, TEST_BREAST_CODE_REPLACEMENTS)
    test = fix_zip_state(test)

    population_columns = get_population_columns(train)
    df_pop = train[['patient_zip3', 'patient_state'] + population_columns].drop_duplicates()
    df_pop = mixed_imputation(df_pop, group_col='patient_zip3')
    df_pop = mixed_imputation(df_pop, group_col='patient_state')

    avg_cols = train.columns[train.columns.str.startswith('Average')].tolist()
    df_avgs = build_weather_aggregates(train, avg_cols)
    train_full = create_feature_matrix(train, df_pop, df_avgs)

    df_avgs_test = build_weather_aggregates(test, avg_cols)
    test_full = test.drop(columns=avg_cols, errors='ignore').merge(
        df_avgs_test,
        how='left',
        on=['patient_zip3', 'patient_state'],
    )
    test_full['age_group'] = pd.cut(
        test_full['patient_age'],
        right=False,
        bins=[0, 30, 40, 50, 60, 70, 80, 90, np.inf],
        labels=list(range(8)),
    ).astype(int)
    test_full['icd_9'] = test_full['breast_cancer_diagnosis_code'].astype(str).str.startswith('17').astype(int)
    test_full['bmi_missing'] = test_full['bmi'].isna().astype(int)
    test_full['bmi_recoded'] = np.where(
        test_full['bmi'].isna(),
        0,
        np.where(
            test_full['bmi'] < 18.5,
            1,
            np.where(
                test_full['bmi'] < 25,
                2,
                np.where(test_full['bmi'] < 30, 3, 4),
            ),
        ),
    )

    payer_zip = (
        train_full.groupby('patient_zip3')['payer_type']
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else 'COMMERCIAL')
        .to_dict()
    )
    test_full['payer_type'] = (
        test_full['payer_type']
        .fillna(test_full['patient_zip3'].map(payer_zip))
        .fillna('COMMERCIAL')
    )
    test_full.columns = test_full.columns.str.replace(' ', '_', regex=False).str.replace('-', '', regex=False)

    return train_full, test_full, avg_cols, payer_zip


def encode_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, OrdinalEncoder]:
    features = train_df[feature_columns].copy()
    test_features = test_df[feature_columns].copy()

    categorical_features = [col for col in feature_columns if train_df[col].dtype == 'object']
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    if categorical_features:
        encoder.fit(features[categorical_features].astype(str))
        features[categorical_features] = encoder.transform(features[categorical_features].astype(str))
        test_features[categorical_features] = encoder.transform(test_features[categorical_features].astype(str))

    return features, test_features, encoder


def train_base_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_holdout: pd.DataFrame,
    y_holdout: pd.Series,
    seed: int = 42,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    models = {
        'ctb': CatBoostRegressor(random_state=seed, learning_rate=0.02, verbose=False, eval_metric='RMSE'),
        'xgb': XGBRegressor(random_state=seed, learning_rate=0.03, max_depth=4, verbosity=0),
        'lgbm': LGBMRegressor(random_state=seed, learning_rate=0.04, verbose=0),
        'rf': RandomForestRegressor(random_state=seed, max_depth=6),
        'gb': GradientBoostingRegressor(random_state=seed, learning_rate=0.05),
        'et': ExtraTreesRegressor(random_state=seed, max_depth=9),
    }

    holdout_metrics: Dict[str, float] = {}
    for name, model in models.items():
        model_clone = clone(model)
        if name == 'ctb':
            model_clone.fit(X_train, y_train, eval_set=(X_holdout, y_holdout), use_best_model=True)
        else:
            model_clone.fit(X_train, y_train)

        predictions = model_clone.predict(X_holdout)
        holdout_metrics[name] = rmse(y_holdout, pd.Series(predictions))
        logger.info('Holdout RMSE for %s: %.5f', name, holdout_metrics[name])
        models[name] = model_clone

    return models, holdout_metrics


def cross_val_predict(
    X: pd.DataFrame,
    y: pd.Series,
    newdata: pd.DataFrame,
    model: object,
    custom_cv: StratifiedKFold,
    stratify_col: pd.Series,
    use_best_model: bool = False,
) -> Tuple[pd.Series, pd.DataFrame]:
    oof_preds: Dict[int, float] = {}
    test_preds: Dict[str, np.ndarray] = {}
    scores: List[float] = []

    for fold, (train_ids, val_ids) in enumerate(custom_cv.split(X, stratify_col)):
        X_tr, X_val = X.iloc[train_ids], X.iloc[val_ids]
        y_tr, y_val = y.iloc[train_ids], y.iloc[val_ids]
        model_clone = clone(model)

        if use_best_model and hasattr(model_clone, 'fit'):
            if hasattr(model_clone, 'eval_set') or model_clone.__class__.__name__ == 'CatBoostRegressor':
                model_clone.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], use_best_model=True, verbose=False)
            else:
                model_clone.fit(X_tr, y_tr)
        elif model_clone.__class__.__name__ == 'XGBRegressor':
            model_clone.fit(X_tr, y_tr, verbose=False)
        else:
            model_clone.fit(X_tr, y_tr)

        val_preds = model_clone.predict(X_val)
        oof_preds.update(dict(zip(val_ids, val_preds)))
        test_preds[f'fold{fold}'] = model_clone.predict(newdata)
        score = rmse(y_val, pd.Series(val_preds))
        scores.append(score)
        logger.info('Fold #%d: %.5f', fold, score)

    test_preds_df = pd.DataFrame(test_preds)
    test_preds_df['mean'] = test_preds_df.mean(axis=1)
    oof_series = pd.Series(oof_preds).sort_index()
    logger.info('Avg CV RMSE: %.5f ± %.5f', np.mean(scores), np.std(scores))
    logger.info('OOF RMSE: %.5f', rmse(y, oof_series))
    return oof_series, test_preds_df


def build_stacking_model() -> StackingRegressor:
    base_learners = [
        ('ridge', RidgeCV(alphas=[0.001, 0.01, 0.05, 0.1, 1, 5, 10, 20, 50, 100])),
        ('meta_cv', RidgeCV(alphas=[0.001, 0.01, 0.05, 0.1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=25)),
        ('tree', DecisionTreeRegressor(max_depth=5)),
        ('gboost', GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_split=2)),
        ('rf', RandomForestRegressor(n_estimators=100)),
        ('meta_cv_2', RidgeCV(alphas=[0.001, 0.01, 0.05, 0.1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=15)),
    ]
    return StackingRegressor(
        estimators=base_learners,
        final_estimator=RidgeCV(alphas=[0.001, 0.01, 0.05, 0.1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=15),
    )


def save_submission(template_path: Path, predictions: pd.Series, output_path: Path) -> Path:
    submission = pd.read_csv(template_path)
    submission[TARGET_COLUMN] = np.clip(predictions.astype(float), a_min=0.0, a_max=np.inf)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return output_path


def persist_artifacts(
    output_dir: Path,
    stacked_model: StackingRegressor,
    test_preds_combined: pd.DataFrame,
    holdout_metrics: Dict[str, float],
    training_history: Optional[Dict[str, float]] = None,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / 'notebook_stacking_model.pkl'
    preds_path = output_dir / 'notebook_test_preds_combined.csv'
    metrics_path = output_dir / 'notebook_holdout_metrics.json'

    import pickle

    with open(model_path, 'wb') as handler:
        pickle.dump(stacked_model, handler)

    test_preds_combined.to_csv(preds_path, index=False)
    summary = {
        'holdout_metrics': holdout_metrics,
        'training_history': training_history or {},
    }
    with open(metrics_path, 'w', encoding='utf-8') as handler:
        json.dump(summary, handler, indent=2)

    return {
        'model': model_path,
        'predictions': preds_path,
        'metrics': metrics_path,
    }


def run_notebook_pipeline(
    train_path: Path,
    test_path: Path,
    template_path: Path,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, Path]:
    train_full, test_full, _, _ = prepare_train_test_data(train_path, test_path)
    if TARGET_COLUMN not in train_full.columns:
        raise KeyError(f'{TARGET_COLUMN} must exist in the training dataset')

    X = train_full[FEATURE_COLUMNS].copy()
    y = train_full[TARGET_COLUMN].copy()
    icd = train_full['breast_cancer_diagnosis_code'].astype(str).str.startswith('17').astype(int)

    X_enc, test_enc, encoder = encode_features(X, test_full, FEATURE_COLUMNS)

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X_enc,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    base_models, holdout_metrics = train_base_models(X_train, y_train, X_holdout, y_holdout, seed=seed)

    if len(icd.unique()) < 2:
        logger.warning('ICD stratification has a single value; switching to KFold for cross-validation')
        from sklearn.model_selection import KFold

        cv = KFold(n_splits=10, shuffle=True, random_state=seed)
    else:
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)

    fold_results = {}
    test_results = {}
    for name, model in base_models.items():
        logger.info('Cross-validating %s', name)
        oof_preds, test_preds = cross_val_predict(
            X_enc,
            y,
            test_enc[X_enc.columns],
            model,
            cv,
            stratify_col=icd,
            use_best_model=(name == 'ctb'),
        )
        fold_results[name] = oof_preds
        test_results[name] = test_preds['mean']

    oof_preds_combined = pd.DataFrame(fold_results)
    test_preds_combined = pd.DataFrame(test_results)

    stacking_model = build_stacking_model()
    stacking_model.fit(oof_preds_combined, y)
    final_predictions = stacking_model.predict(test_preds_combined)
    test_preds_combined['mean'] = final_predictions

    submission_path = output_dir / 'notebook_submission.csv'
    save_submission(template_path, pd.Series(final_predictions, name='prediction'), submission_path)

    artifacts = persist_artifacts(output_dir, stacking_model, test_preds_combined, holdout_metrics)
    artifacts['submission'] = submission_path
    return artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert the exploratory notebook into a professional pipeline script.')
    parser.add_argument('--train-path', default='data/raw/train.csv', help='Path to the training CSV file')
    parser.add_argument('--test-path', default='data/raw/test.csv', help='Path to the test CSV file')
    parser.add_argument('--template-path', default='data/raw/solution_template.csv', help='Path to the submission template CSV')
    parser.add_argument('--output-dir', default='models', help='Directory to write pipeline artifacts')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    return parser.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    artifacts = run_notebook_pipeline(
        Path(args.train_path),
        Path(args.test_path),
        Path(args.template_path),
        Path(args.output_dir),
        seed=args.seed,
    )
    logger.info('Notebook pipeline completed; output artifacts: %s', artifacts)


if __name__ == '__main__':
    main()
