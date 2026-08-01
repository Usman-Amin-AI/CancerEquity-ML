import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flaml import AutoML
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from ..utils import ensure_dir

logger = logging.getLogger(__name__)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def fit_automl_baseline(
    features_dir,
    output_dir,
    seed=42,
    time_budget=60,
    metric='rmse',
    n_jobs=1,
    test_size=0.2,
):
    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    train_features = pd.read_csv(features_dir / 'train_features.csv')
    train_target = pd.read_csv(features_dir / 'train_target.csv').squeeze()
    test_features = pd.read_csv(features_dir / 'test_features.csv')

    if train_features.empty:
        raise ValueError('Training feature dataset is empty')
    if train_target.empty:
        raise ValueError('Training target dataset is empty')

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        train_features,
        train_target,
        test_size=test_size,
        random_state=seed,
    )

    if len(y_train) < 2:
        raise ValueError('AutoML requires at least two training samples to fit a regression model.')

    automl = AutoML()
    auto_n_splits = min(5, len(y_train))
    automl_settings = {
        'time_budget': time_budget,
        'metric': metric,
        'task': 'regression',
        'seed': seed,
        'n_jobs': n_jobs,
        'verbose': 0,
        'n_splits': auto_n_splits,
        'split_type': 'auto',
    }

    logger.info('Starting AutoML baseline training with time budget=%s seconds', time_budget)
    automl.fit(X_train=X_train, y_train=y_train, **automl_settings)

    if not hasattr(automl, 'best_estimator') or automl.best_estimator is None:
        raise ValueError(
            'FLAML AutoML did not return a trained estimator. Increase the time budget or use more calibration data.'
        )

    model_path = output_dir / 'automl_baseline_model.pkl'
    with open(model_path, 'wb') as handler:
        pickle.dump(automl, handler)

    holdout_predictions = automl.predict(X_holdout)
    holdout_root_mean_sq_error = rmse(y_holdout, holdout_predictions)
    calibration_df = pd.DataFrame(
        {
            'true': y_holdout.reset_index(drop=True),
            'prediction': holdout_predictions,
            'abs_error': np.abs(y_holdout.reset_index(drop=True) - holdout_predictions),
        }
    )
    calibration_path = output_dir / 'automl_conformal_calibration.csv'
    calibration_df.to_csv(calibration_path, index=False)

    predictions = pd.DataFrame({'prediction': automl.predict(test_features)})
    predictions_path = output_dir / 'automl_test_preds.csv'
    predictions.to_csv(predictions_path, index=False)

    summary = {
        'best_estimator': automl.best_estimator,
        'best_loss': float(automl.best_loss),
        'best_config': automl.best_config,
        'holdout_rmse': holdout_root_mean_sq_error,
        'train_rows': int(len(train_features)),
        'test_rows': int(len(test_features)),
    }
    summary_path = output_dir / 'automl_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as handler:
        json.dump(summary, handler, indent=2)

    logger.info('Saved AutoML baseline model to %s', model_path)
    logger.info('Saved AutoML test predictions to %s', predictions_path)
    logger.info('Saved AutoML summary to %s', summary_path)
    return {'model': model_path, 'predictions': predictions_path, 'summary': summary_path}


def explain_automl_shap(
    model_path,
    features_dir,
    output_dir,
    top_n=10,
    poverty_threshold=None,
):
    try:
        import shap
    except ImportError as exc:
        raise ImportError('SHAP is required for explanation generation. Install it with `pip install shap`.') from exc

    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    with open(model_path, 'rb') as handler:
        automl = pickle.load(handler)

    train_features = pd.read_csv(features_dir / 'train_features.csv')
    train_protected = pd.read_csv(features_dir / 'train_protected.csv')

    if train_features.empty or train_protected.empty:
        raise ValueError('Feature and protected data are required for SHAP explanations')

    model_predict = lambda X: automl.predict(X)
    logger.info('Creating SHAP explainer for the AutoML baseline model')
    explainer = shap.Explainer(model_predict, train_features)
    shap_values = explainer(train_features)
    shap_array = np.asarray(shap_values.values)
    if shap_array.ndim == 3:
        shap_array = np.mean(np.abs(shap_array), axis=1)
    else:
        shap_array = np.abs(shap_array)

    feature_importance = np.mean(shap_array, axis=0).astype(float)
    summary_df = pd.DataFrame(
        {
            'feature': train_features.columns.tolist(),
            'mean_abs_shap': feature_importance,
        }
    ).sort_values('mean_abs_shap', ascending=False)

    shap_summary_path = output_dir / 'shap_summary.csv'
    summary_df.to_csv(shap_summary_path, index=False)

    if poverty_threshold is None:
        poverty_threshold = float(np.nanmedian(train_protected['poverty'].astype(float)))

    subgroup_importances = {}
    for group_name, group_mask in _iter_groups(train_protected, poverty_threshold):
        group_shap = shap_array[group_mask]
        if group_shap.size == 0:
            subgroup_importances[group_name] = []
            continue
        group_importance = np.mean(group_shap, axis=0)
        top_features = [
            {'feature': col, 'importance': float(val)}
            for col, val in sorted(
                zip(train_features.columns, group_importance),
                key=lambda item: item[1],
                reverse=True,
            )[:top_n]
        ]
        subgroup_importances[group_name] = top_features

    subgroup_path = output_dir / 'shap_subgroup_top_features.json'
    with open(subgroup_path, 'w', encoding='utf-8') as handler:
        json.dump(
            {
                'poverty_threshold': poverty_threshold,
                'subgroup_top_features': subgroup_importances,
            },
            handler,
            indent=2,
        )

    logger.info('Saved SHAP summary to %s', shap_summary_path)
    logger.info('Saved SHAP subgroup top features to %s', subgroup_path)
    return {'shap_summary': shap_summary_path, 'shap_subgroup_top_features': subgroup_path}


def _iter_groups(protected_df, poverty_threshold):
    for race_value in sorted(protected_df['patient_race'].dropna().unique()):
        mask = protected_df['patient_race'] == race_value
        yield f'race_{race_value}', mask.to_numpy()

    low_mask = protected_df['poverty'].astype(float) < poverty_threshold
    high_mask = protected_df['poverty'].astype(float) >= poverty_threshold
    yield f'poverty_below_{poverty_threshold}', low_mask.to_numpy()
    yield f'poverty_at_or_above_{poverty_threshold}', high_mask.to_numpy()


def parse_args():
    parser = argparse.ArgumentParser(description='Train an AutoML baseline and generate SHAP explanations')
    parser.add_argument('--input-dir', default='data/features', help='Directory with feature-engineered data')
    parser.add_argument('--output-dir', default='models', help='Directory to write AutoML artifacts')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--time-budget', type=int, default=60)
    parser.add_argument('--metric', default='rmse')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--shap-output-dir', default='reports', help='Directory to write SHAP reports')
    parser.add_argument('--top-n', type=int, default=10, help='Number of top features to report per subgroup')
    parser.add_argument('--poverty-threshold', type=float, default=None, help='Threshold for high-vs-low poverty subgrouping')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    results = fit_automl_baseline(
        args.input_dir,
        args.output_dir,
        seed=args.seed,
        time_budget=args.time_budget,
        metric=args.metric,
        n_jobs=args.n_jobs,
        test_size=args.test_size,
    )
    explain_automl_shap(
        results['model'],
        args.input_dir,
        args.shap_output_dir,
        top_n=args.top_n,
        poverty_threshold=args.poverty_threshold,
    )


if __name__ == '__main__':
    main()
