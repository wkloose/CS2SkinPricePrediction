import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app import app
from src.drift_detector import FeatureDriftMonitor


def test_drift_monitor_normal_samples_no_drift():
    monitor = FeatureDriftMonitor(min_samples=5, z_threshold=2.0)
    normal_sample = {
        "day_of_week": monitor.baseline_stats["day_of_week"]["mean"],
        "volume_clean": monitor.baseline_stats["volume_clean"]["mean"],
        "price_delta": monitor.baseline_stats["price_delta"]["mean"],
        "volume_delta": monitor.baseline_stats["volume_delta"]["mean"],
        "price_ma_3d": monitor.baseline_stats["price_ma_3d"]["mean"],
        "price_ma_7d": monitor.baseline_stats["price_ma_7d"]["mean"],
    }
    for _ in range(6):
        monitor.record_sample(normal_sample)

    report = monitor.get_report()
    assert report["sample_count"] == 6
    assert report["overall_drift_detected"] is False
    assert report["drifted_features"] == []


def test_drift_monitor_shifted_samples_triggers_drift():
    monitor = FeatureDriftMonitor(min_samples=5, z_threshold=2.0)
    shifted_sample = {
        "day_of_week": 4.0,
        "volume_clean": 3000.0,
        "price_delta": 0.0,
        "volume_delta": 0.0,
        "price_ma_3d": 5000000.0,
        "price_ma_7d": 5500000.0,
    }
    for _ in range(8):
        monitor.record_sample(shifted_sample)

    report = monitor.get_report()
    assert report["overall_drift_detected"] is True
    for feat in ("volume_clean", "price_ma_3d", "price_ma_7d"):
        assert feat in report["drifted_features"]
        assert report["features"][feat]["z_score"] >= 2.0


def test_drift_monitor_reset_clears_window():
    monitor = FeatureDriftMonitor(min_samples=5, z_threshold=2.0)
    for _ in range(6):
        monitor.record_sample({"volume_clean": 3000.0})
    assert monitor.get_report()["sample_count"] == 6

    monitor.reset()
    report = monitor.get_report()
    assert report["sample_count"] == 0
    assert report["overall_drift_detected"] is False


def test_metrics_endpoint_exposes_custom_metrics():
    client = app.test_client()
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    for metric_name in (
        "cs2_api_requests_total",
        "cs2_inference_latency_seconds",
        "cs2_prediction_price_idr",
        "cs2_input_feature_drift_zscore",
        "cs2_data_drift_overall_alert",
    ):
        assert metric_name in body


def test_drift_endpoint_and_predict_error_tracking():
    client = app.test_client()
    drift_resp = client.get("/drift")
    assert drift_resp.status_code == 200
    drift_body = drift_resp.get_json()
    for key in ("window_size", "z_threshold", "overall_drift_detected", "features"):
        assert key in drift_body

    err_resp = client.post("/predict", json={"bad_key": 123})
    assert err_resp.status_code == 400
