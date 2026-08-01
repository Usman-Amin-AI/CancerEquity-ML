import argparse
import logging
from pathlib import Path

import pandas as pd

try:
    from data.ingest import ingest_raw_data
    from data.feature_engineer import prepare_feature_data
    from data.preprocess import preprocess_test, preprocess_train, save_preprocessed
    from models.automl import explain_automl_shap, fit_automl_baseline
    from models.conformal import create_interval_submission, generate_conformal_intervals
    from models.geospatial import aggregate_zip3_metrics
    from models.causal import run_causal_analysis
    from models.evaluate import create_submission
    from models.fair_train import train_fair_pipeline
    from models.train import train_pipeline
    from utils import configure_logging
except ImportError:
    from src.data.ingest import ingest_raw_data
    from src.data.feature_engineer import prepare_feature_data
    from src.data.preprocess import preprocess_test, preprocess_train, save_preprocessed
    from src.models.evaluate import create_submission
    from src.models.train import train_pipeline
    from src.utils import configure_logging
    try:
        from src.models.automl import explain_automl_shap, fit_automl_baseline
    except ImportError:
        explain_automl_shap = None
        fit_automl_baseline = None
    try:
        from src.models.conformal import create_interval_submission, generate_conformal_intervals
    except ImportError:
        create_interval_submission = None
        generate_conformal_intervals = None
    try:
        from src.models.geospatial import aggregate_zip3_metrics
    except ImportError:
        aggregate_zip3_metrics = None
    try:
        from src.models.causal import run_causal_analysis
    except ImportError:
        run_causal_analysis = None


def run_all(args):
    logging.info('Starting full pipeline run')

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    features_dir = Path(args.features_dir)
    models_dir = Path(args.models_dir)

    ingest_raw_data(
        args.train_source,
        args.test_source,
        args.template_source,
        raw_dir,
    )

    train_df = pd.read_csv(raw_dir / 'train.csv')
    test_df = pd.read_csv(raw_dir / 'test.csv')
    train_processed, avg_cols, payer_zip = preprocess_train(train_df)
    test_processed = preprocess_test(test_df, avg_cols=avg_cols, payer_zip=payer_zip)
    save_preprocessed(train_processed, test_processed, processed_dir)

    prepare_feature_data(train_processed, test_processed, features_dir)
    train_pipeline(features_dir, models_dir, seed=args.seed, test_size=args.test_size)
    create_submission(raw_dir / 'solution_template.csv', models_dir / 'test_preds_combined.csv', Path(args.reports_dir))


def parse_args():
    parser = argparse.ArgumentParser(description='Modular MLOps pipeline for metastatic diagnosis delay prediction')
    subparsers = parser.add_subparsers(dest='command', required=True)

    ingest = subparsers.add_parser('ingest', help='Copy raw data into the pipeline data/raw directory')
    ingest.add_argument('--train-source', required=True)
    ingest.add_argument('--test-source', required=True)
    ingest.add_argument('--template-source', required=True)
    ingest.add_argument('--output-dir', default='data/raw')

    preprocess = subparsers.add_parser('preprocess', help='Transform raw data into cleaned data files')
    preprocess.add_argument('--input-dir', default='data/raw')
    preprocess.add_argument('--output-dir', default='data/processed')

    feature = subparsers.add_parser('feature_engineer', help='Generate feature-engineered datasets')
    feature.add_argument('--input-dir', default='data/processed')
    feature.add_argument('--output-dir', default='data/features')

    train = subparsers.add_parser('train', help='Train the final model stack')
    train.add_argument('--input-dir', default='data/features')
    train.add_argument('--output-dir', default='models')
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--test-size', type=float, default=0.2)

    def optional_float(value):
        if value is None or str(value).strip().lower() in ['', 'none']:
            return None
        return float(value)

    fairness = subparsers.add_parser('fairness', help='Train a fairness-aware model using AIF360 reweighing')
    fairness.add_argument('--input-dir', default='data/features')
    fairness.add_argument('--output-dir', default='models')
    fairness.add_argument('--seed', type=int, default=42)
    fairness.add_argument('--test-size', type=float, default=0.2)
    fairness.add_argument('--race-privileged', default='WHITE')
    fairness.add_argument('--poverty-threshold', type=optional_float, default=None)

    automl = subparsers.add_parser('automl', help='Train an AutoML baseline using FLAML')
    automl.add_argument('--input-dir', default='data/features')
    automl.add_argument('--output-dir', default='models')
    automl.add_argument('--seed', type=int, default=42)
    automl.add_argument('--time-budget', type=int, default=60)
    automl.add_argument('--metric', default='rmse')
    automl.add_argument('--n-jobs', type=int, default=1)
    automl.add_argument('--test-size', type=float, default=0.2)

    explain = subparsers.add_parser('explain', help='Create SHAP explanations from an AutoML baseline model')
    explain.add_argument('--model-path', default='models/automl_baseline_model.pkl')
    explain.add_argument('--input-dir', default='data/features')
    explain.add_argument('--output-dir', default='reports')
    explain.add_argument('--top-n', type=int, default=10)
    explain.add_argument('--poverty-threshold', type=optional_float, default=None)

    geospatial = subparsers.add_parser('geospatial', help='Aggregate zip3-level disparities and optional geospatial map outputs')
    geospatial.add_argument('--features-dir', default='data/features')
    geospatial.add_argument('--predictions-path', default='models/test_preds_combined.csv')
    geospatial.add_argument('--output-dir', default='reports')
    geospatial.add_argument('--geometry-path', default=None)
    geospatial.add_argument('--geo-zip-field', default=None)

    causal = subparsers.add_parser('causal', help='Run DoWhy causal analysis on feature-engineered datasets')
    causal.add_argument('--features-dir', default='data/features')
    causal.add_argument('--output-dir', default='reports')
    causal.add_argument('--treatment', default='poverty')
    causal.add_argument('--outcome', default='metastatic_diagnosis_period')
    causal.add_argument('--common-causes', default=None)

    conformal = subparsers.add_parser('conformal', help='Generate conformal prediction intervals from model predictions and calibration residuals')
    conformal.add_argument('--predictions-path', default='models/test_preds_combined.csv')
    conformal.add_argument('--calibration-path', default='models/conformal_calibration.csv')
    conformal.add_argument('--template-path', default='data/raw/solution_template.csv')
    conformal.add_argument('--output-dir', default='reports')
    conformal.add_argument('--confidence', type=float, default=0.9)

    evaluate = subparsers.add_parser('evaluate', help='Generate a Kaggle submission file from stacked model predictions')
    evaluate.add_argument('--template-path', default='data/raw/solution_template.csv')
    evaluate.add_argument('--predictions-path', default='models/test_preds_combined.csv')
    evaluate.add_argument('--output-dir', default='reports')

    full = subparsers.add_parser('run', help='Execute the full pipeline end to end')
    full.add_argument('--train-source', required=True)
    full.add_argument('--test-source', required=True)
    full.add_argument('--template-source', required=True)
    full.add_argument('--raw-dir', default='data/raw')
    full.add_argument('--processed-dir', default='data/processed')
    full.add_argument('--features-dir', default='data/features')
    full.add_argument('--models-dir', default='models')
    full.add_argument('--reports-dir', default='reports')
    full.add_argument('--seed', type=int, default=42)
    full.add_argument('--test-size', type=float, default=0.2)

    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging()

    if args.command == 'ingest':
        ingest_raw_data(args.train_source, args.test_source, args.template_source, args.output_dir)
    elif args.command == 'preprocess':
        import pandas as pd
        from data.preprocess import preprocess_test, preprocess_train, save_preprocessed
        raw_dir = Path(args.input_dir)
        train_df = pd.read_csv(raw_dir / 'train.csv')
        test_df = pd.read_csv(raw_dir / 'test.csv')
        train_processed, avg_cols, payer_zip = preprocess_train(train_df)
        test_processed = preprocess_test(test_df, avg_cols=avg_cols, payer_zip=payer_zip)
        save_preprocessed(train_processed, test_processed, args.output_dir)
    elif args.command == 'feature_engineer':
        import pandas as pd
        from data.feature_engineer import prepare_feature_data
        processed_dir = Path(args.input_dir)
        train_df = pd.read_csv(processed_dir / 'train.csv')
        test_df = pd.read_csv(processed_dir / 'test.csv')
        prepare_feature_data(train_df, test_df, args.output_dir)
    elif args.command == 'train':
        train_pipeline(args.input_dir, args.output_dir, seed=args.seed, test_size=args.test_size)
    elif args.command == 'fairness':
        train_fair_pipeline(
            args.input_dir,
            args.output_dir,
            seed=args.seed,
            test_size=args.test_size,
            privileged_race=args.race_privileged,
            poverty_threshold=args.poverty_threshold,
        )
    elif args.command == 'automl':
        if fit_automl_baseline is None:
            raise ImportError('FLAML is not installed. Install dependencies from requirements.txt to use the AutoML stage.')
        fit_automl_baseline(
            args.input_dir,
            args.output_dir,
            seed=args.seed,
            time_budget=args.time_budget,
            metric=args.metric,
            n_jobs=args.n_jobs,
            test_size=args.test_size,
        )
    elif args.command == 'explain':
        if explain_automl_shap is None:
            raise ImportError('SHAP is not installed. Install dependencies from requirements.txt to generate SHAP explanations.')
        explain_automl_shap(
            args.model_path,
            args.input_dir,
            args.output_dir,
            top_n=args.top_n,
            poverty_threshold=args.poverty_threshold,
        )
    elif args.command == 'geospatial':
        if aggregate_zip3_metrics is None:
            raise ImportError('GeoPandas or geospatial utilities are not installed. Install dependencies from requirements.txt to use the geospatial stage.')
        aggregate_zip3_metrics(
            args.features_dir,
            args.predictions_path,
            args.output_dir,
            geometry_path=args.geometry_path,
            geo_zip_field=args.geo_zip_field,
        )
    elif args.command == 'causal':
        if run_causal_analysis is None:
            raise ImportError('DoWhy or causal utilities are not installed. Install dependencies from requirements.txt to use the causal stage.')
        common_causes = None
        if args.common_causes:
            common_causes = [cause.strip() for cause in args.common_causes.split(',') if cause.strip()]
        run_causal_analysis(
            args.features_dir,
            args.output_dir,
            treatment=args.treatment,
            outcome=args.outcome,
            common_causes=common_causes,
        )
    elif args.command == 'conformal':
        if generate_conformal_intervals is None or create_interval_submission is None:
            raise ImportError('Conformal prediction utilities are unavailable.')
        generate_conformal_intervals(
            args.predictions_path,
            args.calibration_path,
            args.output_dir,
            confidence=args.confidence,
        )
        create_interval_submission(args.template_path, Path(args.output_dir) / 'conformal_intervals.csv', args.output_dir)
    elif args.command == 'evaluate':
        create_submission(args.template_path, args.predictions_path, Path(args.output_dir))
    elif args.command == 'run':
        run_all(args)
    else:
        raise ValueError(f'Unknown command: {args.command}')


if __name__ == '__main__':
    main()
