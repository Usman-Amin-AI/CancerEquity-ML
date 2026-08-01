import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def create_submission(template_path, predictions_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    template = pd.read_csv(template_path)
    predictions = pd.read_csv(predictions_path)

    if 'mean' in predictions.columns:
        submission_values = predictions['mean']
    else:
        submission_values = predictions.iloc[:, 0]

    if len(submission_values) != len(template):
        raise ValueError(
            'Prediction length does not match submission template length: '
            f'{len(submission_values)} != {len(template)}'
        )

    template['metastatic_diagnosis_period'] = np.clip(submission_values, a_min=0, a_max=None)
    submission_path = output_dir / 'submission.csv'
    template.to_csv(submission_path, index=False)

    metrics = {
        'submission_rows': int(len(template)),
        'submission_path': str(submission_path),
    }
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as handler:
        json.dump(metrics, handler, indent=2)

    logger.info('Created submission file %s', submission_path)
    return {'submission': submission_path, 'metrics': metrics_path}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate a submission CSV from stacked model predictions')
    parser.add_argument('--template-path', default='data/raw/solution_template.csv', help='Path to the submission template CSV')
    parser.add_argument('--predictions-path', default='models/test_preds_combined.csv', help='Path to the combined predictions CSV from the training stage')
    parser.add_argument('--output-dir', default='reports', help='Directory to write submission and metrics')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    create_submission(args.template_path, args.predictions_path, args.output_dir)


if __name__ == '__main__':
    main()
