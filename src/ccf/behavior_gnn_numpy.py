#!/usr/bin/env python3
"""Small, dependency-light graph predictor for CCF behavior estimation.

The trace has no reusable job identity across the training and evaluation
windows.  We therefore build a typed co-occurrence graph over supplied
categories (task type and workload label), never over
worker/job IDs.  Two fixed normalized message-passing layers are followed by
a ridge readout trained only on the historical window.  This is intentionally
an auditable NumPy implementation; it does not claim to be a GCN+GRU.
"""

import math
from collections import Counter

import numpy as np


FEATURES = ("task_name", "workload")
NUMERIC = ("cpu", "memory", "gpu")


def _category(row, field):
    value = str(row.get(field) or "").strip()
    return value if value else "__empty__"


class BehaviorGNN:
    """Two-hop typed co-occurrence encoder with a trained linear readout."""

    def __init__(self, ridge=1e-3, clip=(1.0, 7 * 24 * 3600.0), hops=2):
        if not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be positive")
        if hops not in (0, 1, 2):
            raise ValueError("hops must be 0, 1 or 2")
        self.hops = hops
        self.ridge = float(ridge)
        self.clip = tuple(map(float, clip))
        if len(self.clip) != 2 or not all(math.isfinite(v) for v in self.clip) or not 0 < self.clip[0] <= self.clip[1]:
            raise ValueError("clip must contain two finite positive increasing bounds")
        self.nodes = {}
        self.adj = None
        self.node_features = None
        self.propagated = None
        self.mean = np.zeros(3)
        self.scale = np.ones(3)
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.readout = None
        self.fallback = 300.0

    def fit(self, rows):
        rows = list(rows)
        if not rows:
            raise ValueError("training rows must be nonempty")
        if any(not math.isfinite(float(r["duration"])) or float(r["duration"]) <= 0
               or any(not math.isfinite(float(r.get(k, 0) or 0)) or float(r.get(k, 0) or 0) < 0 for k in NUMERIC)
               for r in rows):
            raise ValueError("training labels/resources must be finite, with positive durations and nonnegative requests")
        self.fallback = float(np.median([float(r["duration"]) for r in rows]))
        keys = sorted({(field, _category(r, field)) for r in rows for field in FEATURES})
        self.nodes = {key: i for i, key in enumerate(keys)}
        n = len(keys)
        adjacency = np.eye(n, dtype=float)
        for row in rows:
            ids = [self.nodes[(field, _category(row, field))] for field in FEATURES]
            for left in ids:
                for right in ids:
                    adjacency[left, right] += 1.0
        degree = adjacency.sum(axis=1)
        inv = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
        self.adj = adjacency * inv[:, None] * inv[None, :]
        numeric = np.asarray([[float(r.get(k, 0.0) or 0.0) for k in NUMERIC] for r in rows])
        self.mean = numeric.mean(axis=0)
        self.scale = numeric.std(axis=0)
        self.scale[self.scale < 1e-9] = 1.0
        # Category identity is represented by node degree and the propagated
        # numeric feature; this remains usable for unseen category values.
        node_x = np.zeros((n, 4), dtype=float)
        counts = Counter()
        for row in rows:
            ids = [self.nodes[(field, _category(row, field))] for field in FEATURES]
            for i in ids:
                node_x[i, :3] += (np.asarray([float(row.get(k, 0.0) or 0.0) for k in NUMERIC]) - self.mean) / self.scale
                counts[i] += 1
        for i in range(n):
            if counts[i]:
                node_x[i, :3] /= counts[i]
            node_x[i, 3] = math.log1p(counts[i])
        self.node_features = node_x
        self.propagated = node_x
        for _ in range(self.hops):
            self.propagated = self.adj @ self.propagated
        design = np.vstack([self._event_features(r) for r in rows])
        targets = np.log1p(np.asarray([float(r["duration"]) for r in rows]))
        self.target_mean = float(targets.mean())
        self.target_scale = float(targets.std()) or 1.0
        y = (targets - self.target_mean) / self.target_scale
        gram = design.T @ design + self.ridge * np.eye(design.shape[1])
        self.readout = np.linalg.solve(gram, design.T @ y)
        return self

    def _event_features(self, row, propagated=None):
        numeric = np.asarray([float(row.get(k, 0.0) or 0.0) for k in NUMERIC])
        numeric = (numeric - self.mean) / self.scale
        if not np.all(np.isfinite(numeric)):
            raise ValueError("prediction resources must be finite")
        if propagated is None:
            # For an unseen category, use the mean of the available typed node
            # representations; no evaluation label or job ID is consulted.
            propagated = self.propagated
        vectors = []
        for field in FEATURES:
            key = (field, _category(row, field))
            if key in self.nodes:
                vectors.append(propagated[self.nodes[key]])
        graph = np.mean(vectors, axis=0) if vectors else np.zeros(4)
        return np.r_[1.0, numeric, graph]

    def predict(self, row):
        if self.readout is None:
            raise RuntimeError("fit must be called before predict")
        z = float(self._event_features(row) @ self.readout)
        log_value = min(math.log1p(self.clip[1]), max(math.log1p(self.clip[0]),
                        self.target_mean + self.target_scale * z))
        value = math.expm1(log_value)
        return min(self.clip[1], max(self.clip[0], value))

    def diagnostics(self):
        return {"model": ("numpy_two_hop_typed_gnn" if self.hops == 2 else "numpy_zero_hop_typed_graph"),
                "propagation_hops": self.hops, "nodes": len(self.nodes),
                "ridge": self.ridge, "fallback_duration": self.fallback,
                "features": list(FEATURES), "numeric_features": list(NUMERIC)}
