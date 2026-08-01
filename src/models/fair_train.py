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
)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold, train_test_split

from .fairness import (
    compute_sample_weights,
    require_aif360,
    summarize_fairness,
)
from .train import get_default_models, rmse
try:
    from src.utils import ensure_dir
except ImportError:
    from utils import ensure_dir

logger = logging.getLogger(__name__)


def fit_model(model, X, y, sample_weight=None, use_best_model=False, X_eval=None, y_eval=None):
    fit_params = {}
    if sample_weight is not None:
        fit_params['sample_weight'] = sample_weight

    if use_best_model and X_eval is not None and y_eval is not None:
        fit_params['eval_set'] = [(X_eval, y_eval)]
        fit_params['use_best_model'] = True
        fit_params['verbose'] = False

    if model.__class__.__name__ == 'XGBRegressor':
        fit_params['verbose'] = False

    return model.fit(X, y, **fit_params)


def cv_predict_with_weights(
    X,
    y,
    newdata,
    model,
    custom_cv,
    sample_weight=None,
    stratify_col=None,
    verbose=True,
    use_best_model=False,
):
    oof_preds = {}
    test_preds = {}
    scores = []

    for fold, (train_ids, val_ids) in enumerate(custom_cv.split(X, stratify_col)):
        X_tr, y_tr = X.iloc[train_ids], y.iloc[train_ids]
        X_val, y_val = X.iloc[val_ids], y.iloc[val_ids]
        weight_tr = None
        if sample_weight is not None:
            weight_tr = np.asarray(sample_weight)[train_ids]

        model_clone = clone(model)
        if use_best_model:
            model_clone = fit_model(
                model_clone,
                X_tr,
                y_tr,
                sample_weight=weight_tr,
                use_best_model=True,
                X_eval=X_val,
                y_eval=y_val,
            )
        else:
            model_clone = fit_model(model_clone, X_tr, y_tr, sample_weight=weight_tr)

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


def train_fair_pipeline(
    features_dir,
    output_dir,
    seed=42,
    test_size=0.2,
    privileged_race='WHITE',
    poverty_threshold=None,
):
    require_aif360()
    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    train_df = pd.read_csv(features_dir / 'train_features.csv')
    target = pd.read_csv(features_dir / 'train_target.csv').squeeze()
    protected = pd.read_csv(features_dir / 'train_protected.csv')
    X_test = pd.read_csv(features_dir / 'test_features.csv')

    if 'patient_race' not in protected.columns or 'poverty' not in protected.columns:
        raise KeyError('Protected attributes patient_race and poverty are required for fairness-aware training')

    try:
        X_train, X_holdout, y_train, y_holdout, race_train, race_holdout, poverty_train, poverty_holdout = train_test_split(
            train_df,
            target,
            protected['patient_race'],
            protected['poverty'],
            test_size=test_size,
            random_state=seed,
            stratify=target,
        )
    except ValueError:
        logger.warning('Unable to stratify holdout split by y; dropping stratification to preserve reproducibility')
        X_train, X_holdout, y_train, y_holdout, race_train, race_holdout, poverty_train, poverty_holdout = train_test_split(
            train_df,
            target,
            protected['patient_race'],
            protected['poverty'],
            test_size=test_size,
            random_state=seed,
        )

    if poverty_threshold is None:
        poverty_threshold = float(np.nanmedian(poverty_train.astype(float)))

    weights_train = compute_sample_weights(y_train, race_train, privileged_values=privileged_race)

    models = get_default_models(seed)
    holdout_metrics = {}
    holdout_predictions = {}
    for name, model in models.items():
        model_clone = clone(model)
        model_clone = fit_model(
            model_clone,
            X_train,
            y_train,
            sample_weight=weights_train,
            use_best_model=(name == 'ctb'),
            X_eval=X_holdout,
            y_eval=y_holdout,
        )
        holdout_predictions[name] = model_clone.predict(X_holdout)
        holdout_metrics[name] = float(rmse(y_holdout, holdout_predictions[name]))
        logger.info('Holdout RMSE for %s (fair): %.5f', name, holdout_metrics[name])

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    oof_results = {}
    test_predictions = {}
    full_weights = compute_sample_weights(target, protected['patient_race'], privileged_values=privileged_race)
    for name, model in models.items():
        logger.info('Cross-validating fairness-aware %s', name)
        oof_preds, test_preds_df = cv_predict_with_weights(
            train_df,
            target,
            X_test,
            model,
            cv,
            sample_weight=full_weights,
            stratify_col=protected['patient_race'],
            verbose=True,
            use_best_model=(name == 'ctb'),
        )
        oof_results[name] = oof_preds
        test_predictions[name] = test_preds_df['mean']

    oof_preds_df = pd.DataFrame(oof_results)
    test_preds_combined = pd.DataFrame(test_predictions)
    test_preds_combined_path = output_dir / 'fair_test_preds_combined.csv'
    test_preds_combined.to_csv(test_preds_combined_path, index=False)

    stacking_model = RidgeCV(
        alphas=[.001, .01, .05, .1, 1, 5, 10, 20, 50, 100],
        scoring='neg_root_mean_squared_error',
        cv=15,
    )
    stacking_model.fit(oof_preds_df, target)
    model_path = output_dir / 'fair_stacking_model.pkl'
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
    calibration_path = output_dir / 'fair_conformal_calibration.csv'
    calibration_df.to_csv(calibration_path, index=False)

    fairness_metrics = summarize_fairness(
        y_holdout,
        stacking_holdout,
        race_holdout,
        poverty_holdout,
        privileged_race=privileged_race,
        poverty_threshold=poverty_threshold,
    )

    metrics = {
        'race_privileged': privileged_race,
        'poverty_threshold': poverty_threshold,
        'holdout': holdout_metrics,
        'fairness': fairness_metrics,
    }
    metrics_path = output_dir / 'fairness_metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as handler:
        json.dump(metrics, handler, indent=2)

    logger.info('Saved fairness-aware stacking model to %s', model_path)
    logger.info('Saved fairness-aware test predictions to %s', test_preds_combined_path)
    logger.info('Saved fairness metrics to %s', metrics_path)
    return {'model': model_path, 'predictions': test_preds_combined_path, 'metrics': metrics_path}


def optional_float(value):
    if value is None or str(value).strip().lower() in ['', 'none']:
        return None
    return float(value)


def parse_args():
    parser = argparse.ArgumentParser(description='Train a fairness-aware model using AIF360 reweighing')
    parser.add_argument('--input-dir', default='data/features', help='Directory with feature-engineered train and test data')
    parser.add_argument('--output-dir', default='models', help='Directory to write fairness model and metrics')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for stable fairness training')
    parser.add_argument('--test-size', type=float, default=0.2, help='Holdout test size fraction')
    parser.add_argument('--race-privileged', default='WHITE', help='Privileged race grouping for fairness reweighing')
    parser.add_argument('--poverty-threshold', type=optional_float, default=None, help='Poverty threshold for socioeconomic privilege grouping')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    train_fair_pipeline(
        args.input_dir,
        args.output_dir,
        seed=args.seed,
        test_size=args.test_size,
        privileged_race=args.race_privileged,
        poverty_threshold=args.poverty_threshold,
    )


if __name__ == '__main__':
    main()
