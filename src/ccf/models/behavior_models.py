"""Frozen duration baselines with an explicit shared feature contract."""

import math
import statistics
from collections import defaultdict

import numpy as np

from ccf.models.behavior_gnn_numpy import BehaviorGNN, FEATURES, NUMERIC, _category

MODELS = ('global_median', 'median', 'numeric_ridge', 'ridge', 'graph_zero', 'gnn')


def validate_training(rows):
    if not rows:
        raise ValueError('training rows must be nonempty')
    for row in rows:
        values = [float(row.get(k, 0) or 0) for k in NUMERIC]
        duration = float(row['duration'])
        if not all(math.isfinite(v) and v >= 0 for v in values) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('training resources must be finite/nonnegative and durations finite/positive')


class MedianDuration:
    def __init__(self, by_workload=True):
        self.by_workload = by_workload
        self.estimates = {}

    def fit(self, rows):
        rows = list(rows)
        validate_training(rows)
        self.fallback = statistics.median(float(r['duration']) for r in rows)
        groups = defaultdict(list)
        for row in rows:
            groups[_category(row, 'workload')].append(float(row['duration']))
        self.estimates = {k: statistics.median(v) for k, v in groups.items()}
        return self

    def predict(self, row):
        return self.estimates.get(_category(row, 'workload'), self.fallback) if self.by_workload else self.fallback

    def diagnostics(self):
        return dict(model='workload_median' if self.by_workload else 'global_median',
                    features=['workload'] if self.by_workload else [], update='frozen',
                    fallback_duration=self.fallback)


class RidgeDuration(BehaviorGNN):
    """Same allowed inputs and log target; optional categorical one-hot, no graph."""
    def __init__(self, categorical=True, **kwargs):
        super().__init__(**kwargs)
        self.categorical = categorical
        self.categories = []

    def fit(self, rows):
        rows = list(rows)
        validate_training(rows)
        numeric = np.asarray([[float(r.get(k, 0) or 0) for k in NUMERIC] for r in rows])
        self.mean, self.scale = numeric.mean(axis=0), numeric.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.0
        self.categories = (sorted({(field, _category(r, field)) for r in rows for field in FEATURES})
                           if self.categorical else [])
        targets = np.log1p([float(r['duration']) for r in rows])
        self.target_mean = float(targets.mean())
        self.target_scale = float(targets.std()) or 1.0
        self.fallback = float(np.median([float(r['duration']) for r in rows]))
        design = np.vstack([self._event_features(r) for r in rows])
        y = (targets-self.target_mean) / self.target_scale
        self.readout = np.linalg.solve(design.T @ design + self.ridge*np.eye(design.shape[1]), design.T @ y)
        return self

    def _event_features(self, row, propagated=None):
        numeric = (np.asarray([float(row.get(k, 0) or 0) for k in NUMERIC])-self.mean) / self.scale
        if not np.all(np.isfinite(numeric)):
            raise ValueError('prediction resources must be finite')
        categories = [float(_category(row, field) == value) for field, value in self.categories]
        return np.r_[1.0, numeric, categories]

    def diagnostics(self):
        return dict(model='categorical_numeric_ridge' if self.categorical else 'numeric_ridge',
                    ridge=self.ridge, features=list(FEATURES) if self.categorical else [],
                    numeric_features=list(NUMERIC), category_columns=len(self.categories),
                    fallback_duration=self.fallback, update='frozen')


def make_model(name, rows):
    rows = list(rows)
    validate_training(rows)
    if name == 'global_median':
        model = MedianDuration(False)
    elif name == 'median':
        model = MedianDuration(True)
    elif name in ('numeric_ridge', 'ridge'):
        model = RidgeDuration(categorical=name == 'ridge')
    elif name in ('graph_zero', 'gnn'):
        model = BehaviorGNN(hops=0 if name == 'graph_zero' else 2)
    else:
        raise ValueError(f'unknown behavior model: {name}')
    return model.fit(rows)
