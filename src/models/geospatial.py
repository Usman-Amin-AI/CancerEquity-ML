import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import geopandas as gpd
except ImportError:
    gpd = None


COMMON_ZIP_FIELDS = [
    'ZIP3', 'zip3', 'ZIPCODE', 'ZIP_CODE', 'ZIP', 'ZCTA', 'ZCTA3', 'zip', 'zip_code', 'zcta', 'zcta3'
]


def _normalize_zip3(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    digits = ''.join(ch for ch in text if ch.isdigit())
    if len(digits) >= 3:
        return int(digits[:3])
    return None


def _find_zip3_field(gdf, field_hint=None):
    if field_hint and field_hint in gdf.columns:
        return field_hint
    for field in COMMON_ZIP_FIELDS:
        if field in gdf.columns:
            return field
    raise KeyError('Unable to find a zip-code field in the geometry source. Provide --geo-zip-field if necessary.')


def _load_geodata(geometry_path, zip_field=None):
    if gpd is None:
        raise ImportError('GeoPandas is required for geospatial mapping. Install it with `pip install geopandas`.')

    geometry_path = Path(geometry_path)
    if not geometry_path.exists():
        raise FileNotFoundError(f'Geodata path not found: {geometry_path}')

    gdf = gpd.read_file(str(geometry_path))
    zip_field = _find_zip3_field(gdf, field_hint=zip_field)
    gdf[zip_field] = gdf[zip_field].apply(_normalize_zip3)
    gdf = gdf.dropna(subset=[zip_field]).copy()
    gdf[zip_field] = gdf[zip_field].astype(int)
    gdf = gdf.rename(columns={zip_field: 'patient_zip3'})
    return gdf


def aggregate_zip3_metrics(
    features_dir,
    predictions_path,
    output_dir,
    geometry_path=None,
    geo_zip_field=None,
):
    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_features = pd.read_csv(features_dir / 'train_features.csv')
    train_target = pd.read_csv(features_dir / 'train_target.csv').squeeze()
    test_features = pd.read_csv(features_dir / 'test_features.csv')
    predictions = pd.read_csv(predictions_path)

    if len(predictions) != len(test_features):
        raise ValueError(
            'Prediction file length does not match test feature rows: '
            f'{len(predictions)} != {len(test_features)}'
        )

    if 'patient_zip3' not in test_features.columns or 'patient_zip3' not in train_features.columns:
        raise KeyError('patient_zip3 is required in feature datasets for geospatial aggregation')

    pred_series = predictions['mean'] if 'mean' in predictions.columns else predictions.iloc[:, 0]
    pred_series = pred_series.astype(float)
    test_with_preds = test_features.copy()
    test_with_preds['prediction'] = pred_series.values

    test_zip_agg = (
        test_with_preds.groupby('patient_zip3')
        .agg(
            predicted_delay_mean=('prediction', 'mean'),
            predicted_delay_std=('prediction', 'std'),
            predicted_count=('prediction', 'count'),
            poverty_mean=('poverty', 'mean'),
            patient_age_mean=('patient_age', 'mean'),
        )
        .reset_index()
    )

    train_with_target = train_features.copy()
    train_with_target['true_delay'] = train_target.values
    train_zip_agg = (
        train_with_target.groupby('patient_zip3')
        .agg(
            true_delay_mean=('true_delay', 'mean'),
            true_delay_std=('true_delay', 'std'),
            true_count=('true_delay', 'count'),
            poverty_mean_train=('poverty', 'mean'),
        )
        .reset_index()
    )

    zip3_df = pd.merge(
        test_zip_agg,
        train_zip_agg,
        on='patient_zip3',
        how='outer',
        suffixes=('_test', '_train'),
    )
    zip3_df['delay_gap'] = zip3_df['predicted_delay_mean'] - zip3_df['true_delay_mean']
    zip3_df['count_total'] = zip3_df[['predicted_count', 'true_count']].fillna(0).max(axis=1)
    zip3_df = zip3_df.sort_values('patient_zip3').reset_index(drop=True)

    summary_path = output_dir / 'zip3_disparity_summary.json'
    summary = {
        'zip3_count': int(zip3_df['patient_zip3'].nunique()),
        'prediction_coverage': int(zip3_df['predicted_count'].notna().sum()),
        'true_coverage': int(zip3_df['true_count'].notna().sum()),
        'avg_predicted_delay': float(zip3_df['predicted_delay_mean'].mean()),
        'avg_true_delay': float(zip3_df['true_delay_mean'].mean()),
    }
    with open(summary_path, 'w', encoding='utf-8') as handler:
        json.dump(summary, handler, indent=2)

    output_csv = output_dir / 'zip3_disparities.csv'
    zip3_df.to_csv(output_csv, index=False)
    logger.info('Saved zip3 disparity CSV to %s', output_csv)
    logger.info('Saved zip3 disparity summary to %s', summary_path)

    geometry_output = None
    if geometry_path is not None:
        zip3_gdf = _load_geodata(geometry_path, geo_zip_field)
        merged = zip3_gdf.merge(zip3_df, on='patient_zip3', how='left')
        geometry_output = output_dir / 'zip3_disparities.geojson'
        merged.to_file(geometry_output, driver='GeoJSON')
        logger.info('Saved zip3 disparity map to %s', geometry_output)

    return {
        'csv': output_csv,
        'summary': summary_path,
        'geojson': geometry_output,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Aggregate zip3 geospatial disparities from model predictions')
    parser.add_argument('--features-dir', default='data/features', help='Directory containing feature datasets')
    parser.add_argument('--predictions-path', default='models/test_preds_combined.csv', help='Path to model predictions CSV')
    parser.add_argument('--output-dir', default='reports', help='Output directory for geospatial summaries')
    parser.add_argument('--geometry-path', default=None, help='Optional GeoJSON/shapefile path containing zip3 geometries')
    parser.add_argument('--geo-zip-field', default=None, help='Optional geometry field name containing zip code information')
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    aggregate_zip3_metrics(
        args.features_dir,
        args.predictions_path,
        args.output_dir,
        geometry_path=args.geometry_path,
        geo_zip_field=args.geo_zip_field,
    )


if __name__ == '__main__':
    main()
