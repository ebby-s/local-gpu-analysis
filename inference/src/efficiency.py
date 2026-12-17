"""Serializable efficiency wrapper used by fitting and prediction."""
from __future__ import annotations

import numpy as np


class EfficiencyModel:
    def __init__(self, kind: str, estimator, feature_names: list[str], residual_q: dict):
        self.kind = kind
        self.estimator = estimator
        self.feature_names = feature_names
        self.residual_q = residual_q

    def _x(self, rows: list[dict]) -> np.ndarray:
        return np.array([[r[k] for k in self.feature_names] for r in rows], dtype=float)

    @staticmethod
    def _exp(x):
        return np.exp(np.clip(x, -12, 4.6))

    def predict_one(self, features: dict) -> float:
        x = self._x([features])
        return float(np.clip(self._exp(self.estimator.predict(x))[0], 0.002, 0.995))

    def predict_many(self, rows: list[dict]) -> np.ndarray:
        x = self._x(rows)
        return np.clip(self._exp(self.estimator.predict(x)), 0.002, 0.995)
