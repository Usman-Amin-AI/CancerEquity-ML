import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _get_prediction_series(pred_df):
    if 'mean' in pred_df.columns:
        return pred_df['mean']
    if 'prediction' in pred_df.columns:
        return pred_df['prediction']
    if pred_df.shape[1] == 1:
        return pred_df.iloc[:, 0]
    raise ValueError(
        'Predictions file must contain a single prediction column or a `mean` column.'
    )


def _conformal_quantile(errors, alpha):
    quantile = 1.0 - alpha
    try:
        return float(np.quantile(errors, quantile, method='higher'))
    except TypeError:
        return float(np.quantile(errors, quantile))


def generate_conformal_intervals(
    predictions_path,
    calibration_path,
    output_dir,
    confidence=0.9,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')

    predictions = pd.read_csv(predictions_path)
    calibration = pd.read_csv(calibration_path)

    if 'true' not in calibration.columns or 'prediction' not in calibration.columns:
        raise ValueError('Calibration file must include `true` and `prediction` columns')

    point_predictions = _get_prediction_series(predictions)
    calibration_errors = np.abs(calibration['true'].astype(float) - calibration['prediction'].astype(float))
    alpha = 1.0 - confidence
    conformal_width = _conformal_quantile(calibration_errors, alpha)

    intervals = pd.DataFrame(
        {
            'prediction': point_predictions.astype(float),
            'lower_bound': np.clip(point_predictions.astype(float) - conformal_width, 0.0, None),
            'upper_bound': point_predictions.astype(float) + conformal_width,
        }
    )

    interval_output_path = output_dir / 'conformal_intervals.csv'
    intervals.to_csv(interval_output_path, index=False)

    summary = {
        'confidence': confidence,
        'alpha': alpha,
        'conformal_width': float(conformal_width),
        'calibration_size': int(len(calibration_errors)),
        'predictions_path': str(predictions_path),
        'calibration_path': str(calibration_path),
    }
    summary_path = output_dir / 'conformal_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as handler:
        json.dump(summary, handler, indent=2)

    logger.info('Saved conformal interval file to %s', interval_output_path)
    logger.info('Saved conformal summary to %s', summary_path)
    return {
        'intervals': interval_output_path,
        'summary': summary_path,
    }


def create_interval_submission(template_path, intervals_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    template = pd.read_csv(template_path)
    intervals = pd.read_csv(intervals_path)

    if len(template) != len(intervals):
        raise ValueError(
            'Template and interval prediction lengths do not match: '
            f'{len(template)} != {len(intervals)}'
        )

    if 'prediction' not in intervals.columns or 'lower_bound' not in intervals.columns or 'upper_bound' not in intervals.columns:
        raise ValueError('Interval file must include prediction, lower_bound, and upper_bound columns')

    submission = template.copy()
    submission['metastatic_diagnosis_period'] = np.clip(intervals['prediction'].astype(float), 0.0, None)
    submission_path = output_dir / 'submission_intervals.csv'
    submission.to_csv(submission_path, index=False)

    interval_report = pd.DataFrame(
        {
            'patient_id': template['patient_id'],
            'prediction': intervals['prediction'].astype(float),
            'lower_bound': intervals['lower_bound'].astype(float),
            'upper_bound': intervals['upper_bound'].astype(float),
        }
    )
    interval_report_path = output_dir / 'conformal_interval_report.csv'
    interval_report.to_csv(interval_report_path, index=False)

    logger.info('Created interval submission file %s', submission_path)
    logger.info('Created conformal interval report %s', interval_report_path)
    return {'submission_intervals': submission_path, 'interval_report': interval_report_path}


def parse_args():
    parser = argparse.ArgumentParser(description='Create conformal prediction intervals and interval submissions')
    parser.add_argument('--predictions-path', default='models/test_preds_combined.csv')
    parser.add_argument('--calibration-path', default='models/conformal_calibration.csv')
    parser.add_argument('--output-dir', default='reports')
    parser.add_argument('--confidence', type=float, default=0.9)
    parser.add_argument('--template-path', default='data/raw/solution_template.csv')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    generate_conformal_intervals(
        args.predictions_path,
        args.calibration_path,
        args.output_dir,
        confidence=args.confidence,
    )
    create_interval_submission(args.template_path, Path(args.output_dir) / 'conformal_intervals.csv', args.output_dir)


if __name__ == '__main__':
    main()
