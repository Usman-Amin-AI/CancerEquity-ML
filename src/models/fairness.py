import logging
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd

try:
    from aif360.algorithms.preprocessing import Reweighing
    from aif360.datasets import BinaryLabelDataset
    from aif360.metrics import ClassificationMetric
except ImportError as err:
    Reweighing = None  # type: ignore
    BinaryLabelDataset = None  # type: ignore
    ClassificationMetric = None  # type: ignore
    AIF360_IMPORT_ERROR = err
else:
    AIF360_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


def require_aif360():
    if Reweighing is None or BinaryLabelDataset is None or ClassificationMetric is None:
        raise ImportError(
            'AIF360 is required for fairness-aware modeling. Install it with `pip install aif360`.'
        ) from AIF360_IMPORT_ERROR


def binarize_outcome(y: Union[pd.Series, np.ndarray], threshold: Optional[float] = None) -> Tuple[np.ndarray, float]:
    y_array = np.asarray(y, dtype=float)
    if threshold is None:
        threshold = float(np.nanmedian(y_array))
    labels = np.where(y_array > threshold, 1, 0).astype(int)
    return labels, threshold


def encode_privileged_group(
    values: Union[pd.Series, np.ndarray],
    privileged_values: Optional[Union[Iterable[Any], Any]] = None,
    threshold: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[float]]:
    series = pd.Series(values)
    if threshold is not None:
        encoded = (series.astype(float) < float(threshold)).astype(int).to_numpy()
        return encoded, float(threshold)

    if privileged_values is None:
        if pd.api.types.is_numeric_dtype(series):
            threshold = float(np.nanmedian(series.astype(float)))
            encoded = (series.astype(float) < threshold).astype(int).to_numpy()
            return encoded, threshold
        raise ValueError('privileged_values must be provided for non-numeric protected attributes')

    if isinstance(privileged_values, str) or not isinstance(privileged_values, Iterable):
        privileged_values = [privileged_values]
    privileged = set(privileged_values)
    encoded = series.apply(lambda value: 1 if value in privileged else 0).astype(int).to_numpy()
    return encoded, None


def build_binary_label_dataset(
    labels: Union[pd.Series, np.ndarray],
    protected: Union[pd.Series, np.ndarray],
    privileged_values: Optional[Union[Iterable[Any], Any]] = None,
    protected_threshold: Optional[float] = None,
    label_threshold: Optional[float] = None,
) -> Tuple[Any, float, Optional[float]]:
    require_aif360()
    label_values, resolved_label_threshold = binarize_outcome(labels, threshold=label_threshold)
    protected_values, resolved_protected_threshold = encode_privileged_group(
        protected,
        privileged_values=privileged_values,
        threshold=protected_threshold,
    )
    frame = pd.DataFrame({'label': label_values, 'protected': protected_values}).astype(float)
    dataset = BinaryLabelDataset(
        df=frame,
        label_names=['label'],
        protected_attribute_names=['protected'],
        favorable_label=1,
        unfavorable_label=0,
    )
    return dataset, resolved_label_threshold, resolved_protected_threshold


def compute_sample_weights(
    labels: Union[pd.Series, np.ndarray],
    protected: Union[pd.Series, np.ndarray],
    privileged_values: Union[Iterable[Any], Any],
    protected_threshold: Optional[float] = None,
) -> np.ndarray:
    dataset, _, _ = build_binary_label_dataset(
        labels,
        protected,
        privileged_values,
        protected_threshold=protected_threshold,
    )
    reweigher = Reweighing(
        unprivileged_groups=[{'protected': 0}],
        privileged_groups=[{'protected': 1}],
    )
    reweigher.fit(dataset)
    transformed = reweigher.transform(dataset)
    weights = np.asarray(transformed.instance_weights, dtype=float)
    logger.debug('Computed sample weights for fairness reweighing: min=%s, max=%s', weights.min(), weights.max())
    return weights


def compute_fairness_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    protected: Union[pd.Series, np.ndarray],
    privileged_values: Optional[Union[Iterable[Any], Any]] = None,
    label_threshold: Optional[float] = None,
    protected_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    require_aif360()
    y_true_bin, resolved_label_threshold = binarize_outcome(y_true, threshold=label_threshold)
    y_pred_bin = np.where(np.asarray(y_pred, dtype=float) > resolved_label_threshold, 1, 0).astype(int)
    protected_encoded, resolved_protected_threshold = encode_privileged_group(
        protected,
        privileged_values=privileged_values,
        threshold=protected_threshold,
    )
    true_dataset = BinaryLabelDataset(
        df=pd.DataFrame({'label': y_true_bin, 'protected': protected_encoded}).astype(float),
        label_names=['label'],
        protected_attribute_names=['protected'],
        favorable_label=1,
        unfavorable_label=0,
    )
    pred_dataset = BinaryLabelDataset(
        df=pd.DataFrame({'label': y_pred_bin, 'protected': protected_encoded}).astype(float),
        label_names=['label'],
        protected_attribute_names=['protected'],
        favorable_label=1,
        unfavorable_label=0,
    )
    metric = ClassificationMetric(
        true_dataset,
        pred_dataset,
        unprivileged_groups=[{'protected': 0}],
        privileged_groups=[{'protected': 1}],
    )
    return {
        'privileged_values': privileged_values,
        'protected_threshold': resolved_protected_threshold,
        'label_threshold': resolved_label_threshold,
        'disparate_impact': metric.disparate_impact(),
        'statistical_parity_difference': metric.statistical_parity_difference(),
        'equal_opportunity_difference': metric.equal_opportunity_difference(),
        'average_odds_difference': metric.average_odds_difference(),
        'theil_index': metric.theil_index(),
    }


def summarize_fairness(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    race: Union[pd.Series, np.ndarray],
    poverty: Union[pd.Series, np.ndarray],
    privileged_race: Union[Iterable[Any], Any] = 'WHITE',
    poverty_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    race_metrics = compute_fairness_metrics(y_true, y_pred, race, privileged_values=privileged_race)
    poverty_metrics = compute_fairness_metrics(
        y_true,
        y_pred,
        poverty,
        privileged_values=None,
        protected_threshold=poverty_threshold,
    )
    return {
        'race': race_metrics,
        'poverty': poverty_metrics,
    }
