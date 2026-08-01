import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from dowhy import CausalModel
except ImportError:
    CausalModel = None


def _parse_common_causes(common_causes_str):
    if common_causes_str is None:
        return None
    return [c.strip() for c in common_causes_str.split(',') if c.strip()]


def _select_default_common_causes(df, treatment, outcome):
    excludes = {treatment, outcome, 'patient_zip3'}
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_columns if col not in excludes]


def run_causal_analysis(
    features_dir,
    output_dir,
    treatment='poverty',
    outcome='metastatic_diagnosis_period',
    common_causes=None,
):
    if CausalModel is None:
        raise ImportError('DoWhy is required for causal analysis. Install it with `pip install dowhy`.')

    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X = pd.read_csv(features_dir / 'train_features.csv')
    y = pd.read_csv(features_dir / 'train_target.csv').squeeze()

    if outcome in X.columns:
        raise ValueError(f'Outcome column name {outcome} conflicts with a feature column name')

    df = X.copy()
    df[outcome] = y.values

    if treatment not in df.columns:
        raise KeyError(f'Treatment column {treatment} not found in feature data')

    if common_causes is None or len(common_causes) == 0:
        common_causes = _select_default_common_causes(df, treatment, outcome)
    else:
        missing = [col for col in common_causes if col not in df.columns]
        if missing:
            raise KeyError(f'Common cause columns not found: {missing}')

    if len(common_causes) == 0:
        raise ValueError('At least one common cause is required for causal identification')

    logger.info('Running causal analysis with treatment=%s, outcome=%s', treatment, outcome)
    model = CausalModel(
        data=df,
        treatment=treatment,
        outcome=outcome,
        common_causes=common_causes,
    )
    identified_estimand = model.identify_effect()
    estimate = model.estimate_effect(
        identified_estimand,
        method_name='backdoor.linear_regression',
    )

    refutations = []
    for method in [
        'placebo_treatment_refuter',
        'data_subset_refuter',
        'random_common_cause_refuter',
    ]:
        try:
            refute = model.refute_estimate(
                identified_estimand,
                estimate,
                method_name=method,
            )
            refutations.append(
                {
                    'method': method,
                    'refutation_result': str(refute),
                    'new_effect': float(getattr(refute, 'new_effect', np.nan)),
                }
            )
        except Exception as exc:
            logger.warning('Failed to run refutation %s: %s', method, exc)
            refutations.append(
                {
                    'method': method,
                    'error': str(exc),
                }
            )

    summary = {
        'treatment': treatment,
        'outcome': outcome,
        'common_causes': common_causes,
        'estimand': str(identified_estimand),
        'estimate': {
            'value': float(estimate.value),
            'method': estimate.method_name,
            'model': getattr(estimate, 'learner', None).__class__.__name__ if hasattr(estimate, 'learner') else None,
        },
        'refutations': refutations,
    }

    summary_path = output_dir / 'causal_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as handler:
        json.dump(summary, handler, indent=2)

    logger.info('Saved causal summary to %s', summary_path)
    return {'summary': summary_path}


def parse_args():
    parser = argparse.ArgumentParser(description='Run DoWhy causal analysis on engineered features')
    parser.add_argument('--features-dir', default='data/features', help='Directory containing feature datasets')
    parser.add_argument('--output-dir', default='reports', help='Directory to write causal analysis results')
    parser.add_argument('--treatment', default='poverty', help='Treatment variable for causal estimation')
    parser.add_argument('--outcome', default='metastatic_diagnosis_period', help='Outcome variable for causal estimation')
    parser.add_argument('--common-causes', default=None, help='Comma-separated list of common cause covariates')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    run_causal_analysis(
        args.features_dir,
        args.output_dir,
        treatment=args.treatment,
        outcome=args.outcome,
        common_causes=_parse_common_causes(args.common_causes),
    )


if __name__ == '__main__':
    main()
