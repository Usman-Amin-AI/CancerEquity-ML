import argparse
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeRegressor

try:
    from src.utils import ensure_dir
except ImportError:
    from utils import ensure_dir

logger = logging.getLogger(__name__)


def load_feature_data(features_dir):
    features_dir = Path(features_dir)
    X = pd.read_csv(features_dir / 'train_features.csv')
    y = pd.read_csv(features_dir / 'train_target.csv').squeeze()
    X_test = pd.read_csv(features_dir / 'test_features.csv')
    icd = None
    icd_path = features_dir / 'train_icd.csv'
    if icd_path.exists():
        icd = pd.read_csv(icd_path).squeeze()
    return X, y, X_test, icd


def make_models(seed):
    return {
        'ctb': ('CatBoostRegressor', None),
        'xgb': ('XGBRegressor', None),
        'lgbm': ('LGBMRegressor', None),
        'rf': (RandomForestRegressor(random_state=seed, max_depth=6), None),
        'gb': (GradientBoostingRegressor(random_state=seed, learning_rate=0.05), None),
        'et': (ExtraTreesRegressor(random_state=seed, max_depth=9), None),
    }


def get_default_models(seed):
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    return {
        'ctb': CatBoostRegressor(random_state=seed, learning_rate=0.02, verbose=False, eval_metric='RMSE'),
        'xgb': XGBRegressor(random_state=seed, learning_rate=0.03, max_depth=4, verbosity=0),
        'lgbm': LGBMRegressor(random_state=seed, learning_rate=0.04, verbose=0),
        'rf': RandomForestRegressor(random_state=seed, max_depth=6),
        'gb': GradientBoostingRegressor(random_state=seed, learning_rate=0.05),
        'et': ExtraTreesRegressor(random_state=seed, max_depth=9),
    }


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def fit_models_holdout(X_train, y_train, X_eval, y_eval, seed):
    models = get_default_models(seed)
    metrics = {}
    for name, model in models.items():
        model_clone = clone(model)
        if name == 'ctb':
            model_clone.fit(X_train, y_train, eval_set=(X_eval, y_eval), use_best_model=True, verbose=False)
        else:
            model_clone.fit(X_train, y_train)

        predictions = model_clone.predict(X_eval)
        metrics[name] = float(rmse(y_eval, predictions))
        logger.info('Holdout RMSE for %s: %.5f', name, metrics[name])
    return models, metrics


def cv_predict(X, y, newdata, model, custom_cv, stratify_col=None, verbose=True, use_best_model=False):
    oof_preds = {}
    test_preds = {}
    scores = []

    for fold, (train_ids, val_ids) in enumerate(custom_cv.split(X, stratify_col)):
        X_tr, y_tr = X.iloc[train_ids], y.iloc[train_ids]
        X_val, y_val = X.iloc[val_ids], y.iloc[val_ids]
        model_clone = clone(model)

        if use_best_model and hasattr(model_clone, 'fit'):
            if hasattr(model_clone, 'eval_set') or 'CatBoost' in type(model_clone).__name__:
                model_clone.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], use_best_model=True, verbose=False)
            else:
                model_clone.fit(X_tr, y_tr)
        elif type(model_clone).__name__ == 'XGBRegressor':
            model_clone.fit(X_tr, y_tr, verbose=False)
        else:
            model_clone.fit(X_tr, y_tr)

        val_preds = model_clone.predict(X_val)
        oof_preds.update(dict(zip(val_ids, val_preds)))
        test_preds[f'fold{fold}'] = model_clone.predict(newdata)

        score = rmse(y_val, val_preds)
        scores.append(score)
        if verbose:
            logger.info('Fold #%d: %.5f', fold, score)

    test_preds_df = pd.DataFrame.from_dict(test_preds)
    test_preds_df['mean'] = test_preds_df.mean(axis=1)
    oof_series = pd.Series(oof_preds).sort_index()
    logger.info('Avg fold RMSE: %.5f ± %.5f', np.mean(scores), np.std(scores))
    logger.info('OOF RMSE: %.5f', rmse(y, oof_series))
    return oof_series, test_preds_df


def train_pipeline(features_dir, output_dir, seed=42, test_size=0.2):
    X, y, X_test, icd = load_feature_data(features_dir)
    if icd is None:
        raise FileNotFoundError('train_icd.csv is required in feature data for cross-validation stratification')

    try:
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y,
        )
    except ValueError:
        logger.warning('Unable to stratify holdout split by y; dropping stratification to preserve reproducibility')
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y, test_size=test_size, random_state=seed,
        )

    models = get_default_models(seed)
    holdout_metrics = {}
    for name, model in models.items():
        model_clone = clone(model)
        if name == 'ctb':
            model_clone.fit(X_train, y_train, eval_set=(X_holdout, y_holdout), use_best_model=True, verbose=False)
        else:
            model_clone.fit(X_train, y_train)
        holdout_metrics[name] = float(rmse(y_holdout, model_clone.predict(X_holdout)))
        logger.info('Holdout RMSE for %s: %.5f', name, holdout_metrics[name])

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    if len(icd.unique()) < 2:
        logger.warning('icd stratification has only one class; using KFold instead')
        from sklearn.model_selection import KFold
        cv = KFold(n_splits=10, shuffle=True, random_state=seed)

    oof_results = {}
    test_predictions = {}
    for name, model in models.items():
        logger.info('Cross-validating %s', name)
        oof_preds, test_preds_df = cv_predict(X, y, X_test, model, cv, stratify_col=icd, verbose=True, use_best_model=(name == 'ctb'))
        oof_results[name] = oof_preds
        test_predictions[name] = test_preds_df['mean']

    oof_preds_df = pd.DataFrame(oof_results)
    test_preds_combined = pd.DataFrame(test_predictions)

    test_preds_combined_path = Path(output_dir) / 'test_preds_combined.csv'
    ensure_dir(output_dir)

    meta_model = RidgeCV(
        alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100],
        scoring='neg_root_mean_squared_error',
        cv=5,
    )
    meta_model.fit(oof_preds_df, y)
    logger.info(
        'Meta model R2=%s RMSE=%.5f',
        meta_model.score(oof_preds_df, y),
        rmse(y, meta_model.predict(oof_preds_df)),
    )

    stacking_model = StackingRegressor(
        estimators=[
            ('ridge', RidgeCV(alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100])),
            ('meta_cv', RidgeCV(alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=25)),
            ('tree', DecisionTreeRegressor(max_depth=5)),
            ('gboost', GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_split=2)),
            ('rf', RandomForestRegressor(n_estimators=100)),
            ('meta_cv_2', RidgeCV(alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=15)),
        ],
        final_estimator=RidgeCV(alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100], scoring='neg_root_mean_squared_error', cv=15),
    )
    stacking_model.fit(oof_preds_df, y)
    model_path = Path(output_dir) / 'stacking_model.pkl'
    with open(model_path, 'wb') as handler:
        pickle.dump(stacking_model, handler)

    stacked_test_predictions = stacking_model.predict(test_preds_combined)
    test_preds_combined['mean'] = stacked_test_predictions
    test_preds_combined.to_csv(test_preds_combined_path, index=False)

    holdout_stack = pd.DataFrame(holdout_predictions)
    stacking_holdout = stacking_model.predict(holdout_stack)
    calibration_df = pd.DataFrame(
        {
            'true': y_holdout.reset_index(drop=True),
            'prediction': stacking_holdout,
            'abs_error': np.abs(y_holdout.reset_index(drop=True) - stacking_holdout),
        }
    )
    calibration_path = Path(output_dir) / 'conformal_calibration.csv'
    calibration_df.to_csv(calibration_path, index=False)

    metrics = {
        'holdout': holdout_metrics,
        'meta_r2': float(meta_model.score(oof_preds_df, y)),
        'meta_rmse': float(rmse(y, meta_model.predict(oof_preds_df))),
    }
    metrics_path = Path(output_dir) / 'holdout_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as handler:
        json.dump(metrics, handler, indent=2)

    logger.info('Saved stacking model to %s', model_path)
    logger.info('Saved combined test predictions to %s', test_preds_combined_path)
    logger.info('Saved training metrics to %s', metrics_path)
    return {'model': model_path, 'predictions': test_preds_combined_path, 'metrics': metrics_path}


def parse_args():
    parser = argparse.ArgumentParser(description='Train final stacking model using feature-engineered data')
    parser.add_argument('--input-dir', default='data/features', help='Directory with feature-engineered train and test data')
    parser.add_argument('--output-dir', default='models', help='Directory to write models and predictions')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for all training stages')
    parser.add_argument('--test-size', type=float, default=0.2, help='Holdout test size fraction')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    train_pipeline(args.input_dir, args.output_dir, seed=args.seed, test_size=args.test_size)


if __name__ == '__main__':
    main()
