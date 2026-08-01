import json
import logging
import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.utils import configure_logging

logger = logging.getLogger(__name__)
configure_logging()

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(os.getenv('MODEL_PATH', ROOT_DIR / 'models' / 'stacking_model.pkl'))
DEFAULT_ENCODER_PATH = Path(os.getenv('ENCODER_PATH', ROOT_DIR / 'data' / 'features' / 'ordinal_encoder.pkl'))
DEFAULT_METADATA_PATH = Path(os.getenv('FEATURE_METADATA_PATH', ROOT_DIR / 'data' / 'features' / 'feature_metadata.json'))
DEFAULT_CALIBRATION_PATH = Path(os.getenv('CALIBRATION_PATH', ROOT_DIR / 'models' / 'conformal_calibration.csv'))
DEFAULT_FAIRNESS_PATH = Path(os.getenv('FAIRNESS_PATH', ROOT_DIR / 'models' / 'fairness_metrics.json'))
DEFAULT_BACKGROUND_PATH = Path(os.getenv('BACKGROUND_FEATURES_PATH', ROOT_DIR / 'data' / 'features' / 'train_features.csv'))

app = FastAPI(
    title='CancerEquity Clinical Decision Support API',
    description='FastAPI service exposing the best stacking model for metastatic diagnosis delay prediction with uncertainty and fairness metadata.',
    version='0.1.0',
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f'JSON file not found: {path}')
    with open(path, 'r', encoding='utf-8') as handler:
        return json.load(handler)


def _load_pickle(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f'Pickle file not found: {path}')
    with open(path, 'rb') as handler:
        return pickle.load(handler)


def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return pd.read_csv(path)


def _get_feature_columns(metadata: Dict[str, Any]) -> List[str]:
    if 'feature_columns' not in metadata:
        raise KeyError('Feature metadata must include feature_columns')
    return metadata['feature_columns']


def _get_categorical_columns(metadata: Dict[str, Any]) -> List[str]:
    return metadata.get('categorical_columns', [])


def load_model_resources(
    model_path: Path = DEFAULT_MODEL_PATH,
    encoder_path: Path = DEFAULT_ENCODER_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    calibration_path: Path = DEFAULT_CALIBRATION_PATH,
    fairness_path: Path = DEFAULT_FAIRNESS_PATH,
    background_path: Path = DEFAULT_BACKGROUND_PATH,
) -> Dict[str, Any]:
    resources: Dict[str, Any] = {}
    resources['model_path'] = Path(model_path)
    resources['encoder_path'] = Path(encoder_path)
    resources['metadata_path'] = Path(metadata_path)
    resources['calibration_path'] = Path(calibration_path)
    resources['fairness_path'] = Path(fairness_path)
    resources['background_path'] = Path(background_path)

    resources['model'] = _load_pickle(resources['model_path'])
    resources['encoder'] = _load_pickle(resources['encoder_path'])
    resources['metadata'] = _load_json(resources['metadata_path'])
    resources['calibration'] = _load_csv(resources['calibration_path'])
    resources['fairness_metrics'] = None
    if resources['fairness_path'].exists():
        resources['fairness_metrics'] = _load_json(resources['fairness_path'])
    resources['background'] = None
    if resources['background_path'].exists():
        resources['background'] = pd.read_csv(resources['background_path'])
    return resources


def prepare_patient_features(
    patient_data: Dict[str, Any],
    metadata: Dict[str, Any],
    encoder: Any,
) -> pd.DataFrame:
    feature_columns = _get_feature_columns(metadata)
    missing = [col for col in feature_columns if col not in patient_data]
    if missing:
        raise ValueError(f'Missing required patient features: {missing}')

    features = {col: patient_data[col] for col in feature_columns}
    features_df = pd.DataFrame([features], columns=feature_columns)

    categorical_columns = _get_categorical_columns(metadata)
    numeric_columns = [col for col in feature_columns if col not in categorical_columns]
    try:
        features_df[numeric_columns] = features_df[numeric_columns].astype(float)
    except Exception as exc:
        raise ValueError(f'Failed to cast numeric inputs: {exc}') from exc

    if categorical_columns:
        for col in categorical_columns:
            if col not in features_df.columns:
                raise KeyError(f'Missing categorical column: {col}')
        try:
            features_df[categorical_columns] = encoder.transform(
                features_df[categorical_columns].astype(str)
            )
        except Exception as exc:
            raise ValueError(f'Failed to encode categorical inputs: {exc}') from exc

    return features_df


def compute_conformal_interval(
    prediction: float,
    calibration: Optional[pd.DataFrame],
    confidence: float = 0.9,
) -> Optional[Dict[str, float]]:
    if calibration is None:
        return None
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    if 'true' not in calibration.columns or 'prediction' not in calibration.columns:
        raise ValueError('Calibration CSV must include `true` and `prediction` columns')

    calibration_errors = np.abs(calibration['true'].astype(float) - calibration['prediction'].astype(float))
    alpha = 1.0 - confidence
    try:
        width = float(np.quantile(calibration_errors, 1.0 - alpha, method='higher'))
    except TypeError:
        width = float(np.quantile(calibration_errors, 1.0 - alpha))
    return {
        'lower_bound': max(0.0, float(prediction) - width),
        'upper_bound': float(prediction) + width,
        'confidence': confidence,
        'conformal_width': width,
    }


def explain_feature_contributions(
    model: Any,
    features_df: pd.DataFrame,
    background_df: Optional[pd.DataFrame],
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    if background_df is None or background_df.empty:
        return []
    try:
        import shap

        sample_background = background_df
        if len(sample_background) > 100:
            sample_background = sample_background.sample(n=100, random_state=42)
        explainer = shap.Explainer(model.predict, sample_background)
        shap_values = explainer(features_df)
        values = np.asarray(shap_values.values)
        if values.ndim == 3:
            values = np.mean(values, axis=1)
        if values.ndim == 2:
            values = values[0]
        else:
            values = np.asarray(values).flatten()

        result = []
        feature_names = list(features_df.columns)
        for feature, value in zip(feature_names, values):
            result.append(
                {
                    'feature': feature,
                    'contribution': float(value),
                    'abs_contribution': float(abs(value)),
                }
            )
        result.sort(key=lambda item: item['abs_contribution'], reverse=True)
        return result[:top_n]
    except Exception as exc:
        logger.warning('SHAP explanations unavailable: %s', exc)
        return []


def predict_patient(
    patient_data: Dict[str, Any],
    resources: Dict[str, Any],
    confidence: float = 0.9,
    top_n: int = 5,
    include_fairness: bool = True,
    include_contributions: bool = True,
) -> Dict[str, Any]:
    metadata = resources['metadata']
    encoder = resources['encoder']
    model = resources['model']

    features_df = prepare_patient_features(patient_data, metadata, encoder)
    prediction = float(model.predict(features_df)[0])
    interval = compute_conformal_interval(prediction, resources.get('calibration'), confidence)
    fairness_summary = resources.get('fairness_metrics') if include_fairness else None
    contributions = []
    if include_contributions:
        contributions = explain_feature_contributions(
            model,
            features_df,
            resources.get('background'),
            top_n=top_n,
        )

    return {
        'prediction': prediction,
        'prediction_interval': interval,
        'confidence': confidence,
        'fairness_metrics': fairness_summary,
        'top_contributing_factors': contributions,
        'used_features': list(features_df.columns),
    }


@lru_cache(maxsize=1)
def _load_application_resources() -> Dict[str, Any]:
    return load_model_resources(
        model_path=DEFAULT_MODEL_PATH,
        encoder_path=DEFAULT_ENCODER_PATH,
        metadata_path=DEFAULT_METADATA_PATH,
        calibration_path=DEFAULT_CALIBRATION_PATH,
        fairness_path=DEFAULT_FAIRNESS_PATH,
        background_path=DEFAULT_BACKGROUND_PATH,
    )


@app.on_event('startup')
def startup_event() -> None:
    try:
        _load_application_resources()
        logger.info('Successfully loaded model resources for clinical decision support API')
    except Exception as exc:
        logger.exception('Failed to load model resources during startup: %s', exc)


@app.get('/health')
def health_check() -> Dict[str, str]:
    return {'status': 'ok'}


@app.get('/metadata')
def metadata() -> Dict[str, Any]:
    resources = _load_application_resources()
    metadata = resources['metadata']
    return {
        'feature_columns': metadata.get('feature_columns', []),
        'categorical_columns': metadata.get('categorical_columns', []),
    }


@app.post('/predict')
def predict(
    patient_data: Dict[str, Any],
    confidence: float = Query(0.9, gt=0.0, lt=1.0),
    top_n: int = Query(5, gt=0),
    include_fairness: bool = Query(True),
    include_contributions: bool = Query(True),
) -> Dict[str, Any]:
    resources = _load_application_resources()
    try:
        response = predict_patient(
            patient_data,
            resources,
            confidence=confidence,
            top_n=top_n,
            include_fairness=include_fairness,
            include_contributions=include_contributions,
        )
        return response
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception('Prediction failed: %s', exc)
        raise HTTPException(status_code=500, detail='Prediction failed due to an internal error') from exc
