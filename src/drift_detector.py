import os
import threading
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

DEFAULT_MONITORED_FEATURES: List[str] = [
    "day_of_week",
    "volume_clean",
    "price_delta",
    "volume_delta",
    "price_ma_3d",
    "price_ma_7d",
]

FALLBACK_BASELINE_STATS: Dict[str, Dict[str, float]] = {
    "day_of_week": {"mean": 4.0, "std": 0.0},
    "volume_clean": {"mean": 155.081081, "std": 200.506356},
    "price_delta": {"mean": 0.0, "std": 0.0},
    "volume_delta": {"mean": 0.0, "std": 0.0},
    "price_ma_3d": {"mean": 538771.756757, "std": 799680.050475},
    "price_ma_7d": {"mean": 538771.756757, "std": 799680.050475},
}


class FeatureDriftMonitor:
    """Thread-safe sliding-window monitor for input feature summary statistics and drift."""

    def __init__(
        self,
        baseline_path: str = "data/processed/cs2_market_features.csv",
        features: Optional[List[str]] = None,
        window_size: int = 100,
        min_samples: int = 5,
        z_threshold: float = 2.0,
    ) -> None:
        self.features: List[str] = list(features or DEFAULT_MONITORED_FEATURES)
        self.window_size: int = window_size
        self.min_samples: int = min_samples
        self.z_threshold: float = z_threshold
        self._lock = threading.Lock()

        self.baseline_stats: Dict[str, Dict[str, float]] = self._load_baseline(baseline_path)
        self._windows: Dict[str, deque] = {
            feat: deque(maxlen=self.window_size) for feat in self.features
        }
        self._prediction_window: deque = deque(maxlen=self.window_size)

    def _load_baseline(self, baseline_path: str) -> Dict[str, Dict[str, float]]:
        stats: Dict[str, Dict[str, float]] = {
            feat: dict(FALLBACK_BASELINE_STATS.get(feat, {"mean": 0.0, "std": 1.0}))
            for feat in self.features
        }
        if baseline_path and os.path.exists(baseline_path):
            try:
                df = pd.read_csv(baseline_path)
                for feat in self.features:
                    if feat in df.columns:
                        series = pd.to_numeric(df[feat], errors="coerce").dropna()
                        if len(series) > 0:
                            stats[feat] = {
                                "mean": float(series.mean()),
                                "std": float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                            }
            except Exception:
                pass
        return stats

    def _compute_feature_metrics(self, feat: str) -> Dict[str, object]:
        base = self.baseline_stats[feat]
        baseline_mean = float(base["mean"])
        baseline_std = float(base["std"])
        values = list(self._windows[feat])
        count = len(values)

        if count == 0:
            return {
                "sample_count": 0,
                "baseline_mean": round(baseline_mean, 4),
                "baseline_std": round(baseline_std, 4),
                "current_mean": round(baseline_mean, 4),
                "current_std": 0.0,
                "z_score": 0.0,
                "mean_shift_ratio": 0.0,
                "drift_detected": False,
            }

        arr = np.asarray(values, dtype=float)
        current_mean = float(np.mean(arr))
        current_std = float(np.std(arr, ddof=1)) if count > 1 else 0.0
        effective_std = baseline_std if baseline_std > 1e-6 else max(abs(baseline_mean) * 0.25, 1.0)
        z_score = abs(current_mean - baseline_mean) / max(effective_std, 1e-6)
        mean_shift_ratio = abs(current_mean - baseline_mean) / max(abs(baseline_mean), 1.0)
        drift_detected = bool(count >= self.min_samples and z_score >= self.z_threshold)

        return {
            "sample_count": count,
            "baseline_mean": round(baseline_mean, 4),
            "baseline_std": round(baseline_std, 4),
            "current_mean": round(current_mean, 4),
            "current_std": round(current_std, 4),
            "z_score": round(z_score, 4),
            "mean_shift_ratio": round(mean_shift_ratio, 4),
            "drift_detected": drift_detected,
        }

    def record_sample(self, feature_values: Dict[str, float]) -> Dict[str, Dict[str, object]]:
        """Record one observation of monitored input features and return updated metrics."""
        with self._lock:
            for feat in self.features:
                if feat in feature_values and feature_values[feat] is not None:
                    try:
                        val = float(feature_values[feat])
                        if np.isfinite(val):
                            self._windows[feat].append(val)
                    except (TypeError, ValueError):
                        continue
            return {feat: self._compute_feature_metrics(feat) for feat in self.features}

    def record_predictions(self, predictions: List[float]) -> Optional[float]:
        """Record predicted prices and return the updated rolling mean prediction."""
        with self._lock:
            for pred in predictions:
                try:
                    val = float(pred)
                    if np.isfinite(val):
                        self._prediction_window.append(val)
                except (TypeError, ValueError):
                    continue
            if not self._prediction_window:
                return None
            return float(np.mean(self._prediction_window))

    def get_report(self) -> Dict[str, object]:
        """Return a JSON-serializable summary of current drift status across all features."""
        with self._lock:
            feature_report = {feat: self._compute_feature_metrics(feat) for feat in self.features}
            drifted_features = [
                feat for feat, stats in feature_report.items() if stats["drift_detected"]
            ]
            sample_count = max(
                (int(stats["sample_count"]) for stats in feature_report.values()),
                default=0,
            )
            return {
                "window_size": self.window_size,
                "min_samples": self.min_samples,
                "z_threshold": self.z_threshold,
                "sample_count": sample_count,
                "overall_drift_detected": len(drifted_features) > 0,
                "drifted_features": drifted_features,
                "features": feature_report,
            }

    def reset(self) -> None:
        """Clear all sliding windows for repeatable tests or demonstrations."""
        with self._lock:
            for feat in self.features:
                self._windows[feat].clear()
            self._prediction_window.clear()
