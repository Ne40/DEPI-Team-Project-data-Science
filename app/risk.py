"""Feature construction and inference shared by the dashboard."""
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score,
    balanced_accuracy_score, precision_score, accuracy_score, confusion_matrix)

TEMPORAL = ['hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos', 'is_weekend']
SUPPORTED = {'latitude','longitude','link_length_m','road_class_m','road_class_a','road_class_b',
             'prior_link_events','prior_road_events','history_years','available_aadf', *TEMPORAL}


def scenario_features(road_row, utc_hours, features):
    unsupported = set(features) - SUPPORTED
    if unsupported:
        raise ValueError(f'Scenario mode cannot supply: {sorted(unsupported)}. Use recorded test rows instead.')
    local = pd.DatetimeIndex(utc_hours).tz_convert('Europe/London')
    result = pd.DataFrame(index=range(len(local)))
    for col in features:
        if col not in TEMPORAL:
            result[col] = float(road_row[col]) if pd.notna(road_row[col]) else np.nan
    for name, values, period in [('hour', local.hour, 24), ('weekday', local.dayofweek, 7), ('month', local.month - 1, 12)]:
        result[name + '_sin'] = np.sin(2 * np.pi * values / period)
        result[name + '_cos'] = np.cos(2 * np.pi * values / period)
    result['is_weekend'] = (local.dayofweek >= 5).astype(int)
    return result[features].astype('float32')


def score_rows(bundle, frame, features):
    X = frame[features].astype('float32')
    raw = bundle['model'].predict_proba(X)[:, 1]
    clipped = np.clip(raw, 1e-7, 1 - 1e-7)
    calibrated = bundle['calibrator'].predict_proba(np.log(clipped / (1 - clipped)).reshape(-1, 1))[:, 1]
    return raw, calibrated


def evaluate(frame, scores, threshold):
    y = frame.target.to_numpy(dtype=int)
    w = frame.evaluation_weight.to_numpy(dtype=float)
    pred = scores >= threshold
    if len(np.unique(y)) != 2:
        raise ValueError('Both classes are required for evaluation.')
    return {'ROC-AUC': roc_auc_score(y, scores, sample_weight=w),
            'Balanced accuracy': balanced_accuracy_score(y, pred, sample_weight=w),
            'Recall': recall_score(y, pred, sample_weight=w),
            'Precision': precision_score(y, pred, sample_weight=w, zero_division=0),
            'Accuracy': accuracy_score(y, pred, sample_weight=w),
            'Average precision': average_precision_score(y, scores, sample_weight=w),
            'Alert fraction': np.average(pred, weights=w)}, confusion_matrix(y, pred, labels=[0, 1])
