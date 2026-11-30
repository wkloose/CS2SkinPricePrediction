import logging
import os
import pickle
import time
from typing import Dict, List, Tuple

import numpy as np
import requests
from flask import Flask, Response, jsonify, request
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.drift_detector import DEFAULT_MONITORED_FEATURES, FeatureDriftMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

app = Flask(__name__)

MODEL_PATH = "models/model.pkl" if os.path.exists("models/model.pkl") else "model.pkl"
logging.info("Memuat model dari: %s...", MODEL_PATH)

try:
    with open(MODEL_PATH, "rb") as f:
        saved_payload = pickle.load(f)
        if isinstance(saved_payload, dict) and "model" in saved_payload:
            model = saved_payload["model"]
            feature_names = saved_payload.get("feature_names", [])
            model_name = saved_payload.get("model_name", "rf_tuned_deep_20261018")
        else:
            model = saved_payload
            feature_names = []
            model_name = "rf_tuned_deep_20261018"
    logging.info("Model '%s' berhasil dimuat. Total fitur yang diharapkan: %d", model_name, len(feature_names))
except Exception as e:
    logging.error("Gagal memuat model: %s", str(e))
    model = None
    feature_names = []
    model_name = "cs2-skin-price-predictor"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MODEL_SERVING_URL = os.getenv("MODEL_SERVING_URL", "").strip()
BASELINE_DATA_PATH = os.getenv("BASELINE_DATA_PATH", "data/processed/cs2_market_features.csv")
DB_HOST = os.getenv("DB_HOST", "postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "mlops_db")
DB_USER = os.getenv("DB_USER", "mlops_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "mlops_password")

REQUEST_COUNTER = Counter(
    "cs2_api_requests_total",
    "Total HTTP requests received by the CS2 prediction API",
    ["endpoint", "method", "status"],
)
PREDICTION_ERROR_COUNTER = Counter(
    "cs2_prediction_errors_total",
    "Total errors encountered during prediction requests",
    ["error_type"],
)
INFERENCE_LATENCY = Histogram(
    "cs2_inference_latency_seconds",
    "Inference latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PREDICTION_PRICE_HISTOGRAM = Histogram(
    "cs2_prediction_price_idr",
    "Distribution of predicted CS2 skin prices in IDR",
    buckets=(50000, 100000, 250000, 500000, 1000000, 2000000, 5000000, 10000000),
)
PREDICTION_PRICE_LAST = Gauge(
    "cs2_prediction_price_last_idr",
    "Most recent predicted CS2 skin price in IDR",
)
PREDICTION_PRICE_MEAN = Gauge(
    "cs2_prediction_price_mean_idr",
    "Rolling mean predicted CS2 skin price in IDR",
)
FEATURE_BASELINE_MEAN = Gauge(
    "cs2_input_feature_baseline_mean",
    "Baseline training mean for monitored input feature",
    ["feature"],
)
FEATURE_CURRENT_MEAN = Gauge(
    "cs2_input_feature_current_mean",
    "Rolling window mean for monitored input feature",
    ["feature"],
)
FEATURE_CURRENT_STD = Gauge(
    "cs2_input_feature_current_std",
    "Rolling window standard deviation for monitored input feature",
    ["feature"],
)
FEATURE_DRIFT_ZSCORE = Gauge(
    "cs2_input_feature_drift_zscore",
    "Z-score shift between rolling mean and training baseline mean",
    ["feature"],
)
FEATURE_MEAN_SHIFT_RATIO = Gauge(
    "cs2_input_feature_mean_shift_ratio",
    "Relative mean shift ratio compared to baseline mean",
    ["feature"],
)
FEATURE_DRIFT_DETECTED = Gauge(
    "cs2_data_drift_detected",
    "Binary indicator (1=drift, 0=normal) per monitored input feature",
    ["feature"],
)
OVERALL_DRIFT_ALERT = Gauge(
    "cs2_data_drift_overall_alert",
    "Overall data drift indicator across monitored input features (1=drift, 0=normal)",
)

drift_monitor = FeatureDriftMonitor(baseline_path=BASELINE_DATA_PATH)


def sync_drift_gauges() -> None:
    """Synchronize Prometheus drift gauges with the current FeatureDriftMonitor state."""
    report = drift_monitor.get_report()
    for feat, stats in report["features"].items():
        FEATURE_BASELINE_MEAN.labels(feature=feat).set(stats["baseline_mean"])
        FEATURE_CURRENT_MEAN.labels(feature=feat).set(stats["current_mean"])
        FEATURE_CURRENT_STD.labels(feature=feat).set(stats["current_std"])
        FEATURE_DRIFT_ZSCORE.labels(feature=feat).set(stats["z_score"])
        FEATURE_MEAN_SHIFT_RATIO.labels(feature=feat).set(stats["mean_shift_ratio"])
        FEATURE_DRIFT_DETECTED.labels(feature=feat).set(1.0 if stats["drift_detected"] else 0.0)
    OVERALL_DRIFT_ALERT.set(1.0 if report["overall_drift_detected"] else 0.0)


sync_drift_gauges()


def get_db_connection():
    """Membuat koneksi ke database PostgreSQL metadata."""
    try:
        import psycopg2
        conn = psycopg2.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            connect_timeout=3,
        )
        return conn
    except Exception as e:
        logging.warning("Koneksi DB belum tersedia (%s:%s): %s", DB_HOST, DB_PORT, str(e))
        return None


def init_db():
    """Inisialisasi tabel pencatatan inferensi jika belum ada."""
    conn = get_db_connection()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS inference_logs (
                        id SERIAL PRIMARY KEY,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        model_name VARCHAR(100),
                        features_count INT,
                        predicted_price DOUBLE PRECISION,
                        unit VARCHAR(10)
                    );
                """)
                conn.commit()
                logging.info("Tabel inference_logs siap digunakan.")
        except Exception as e:
            logging.error("Gagal inisialisasi tabel: %s", str(e))
        finally:
            conn.close()


init_db()


def check_mlflow_status():
    """Memeriksa keterjangkauan MLflow tracking server via nama layanan."""
    try:
        resp = requests.get(f"{MLFLOW_TRACKING_URI}/health", timeout=2)
        if resp.status_code == 200:
            return {"status": "connected", "uri": MLFLOW_TRACKING_URI}
    except Exception:
        pass
    try:
        resp = requests.get(f"{MLFLOW_TRACKING_URI}/", timeout=2)
        if resp.status_code == 200:
            return {"status": "connected", "uri": MLFLOW_TRACKING_URI}
    except Exception as e:
        return {"status": "disconnected", "uri": MLFLOW_TRACKING_URI, "error": str(e)}
    return {"status": "reachable", "uri": MLFLOW_TRACKING_URI}


def check_db_status():
    """Memeriksa status konektivitas PostgreSQL."""
    conn = get_db_connection()
    if conn:
        conn.close()
        return {"status": "connected", "host": DB_HOST, "database": DB_NAME}
    return {"status": "disconnected", "host": DB_HOST, "database": DB_NAME}


def _extract_monitored_rows(
    payload: dict, expected_len: int
) -> Tuple[np.ndarray, List[Dict[str, float]], dict]:
    """Parse either LK-09 'features' or LK-10 'dataframe_split' payloads."""
    if "dataframe_split" in payload:
        split_obj = payload["dataframe_split"]
        if not isinstance(split_obj, dict) or "data" not in split_obj:
            raise ValueError("Payload 'dataframe_split' harus memiliki field 'data'.")
        columns = split_obj.get("columns", [])
        rows = split_obj.get("data", [])
        features_arr = np.array(rows, dtype=float)
        if features_arr.ndim == 1:
            features_arr = features_arr.reshape(1, -1)

        monitored_samples: List[Dict[str, float]] = []
        col_index = {col: idx for idx, col in enumerate(columns)}
        for row in features_arr:
            sample: Dict[str, float] = {}
            for pos, feat in enumerate(DEFAULT_MONITORED_FEATURES):
                idx = col_index.get(feat, pos)
                if idx < len(row):
                    sample[feat] = float(row[idx])
            monitored_samples.append(sample)

        if features_arr.shape[1] < expected_len:
            padding = np.zeros((features_arr.shape[0], expected_len - features_arr.shape[1]))
            features_arr = np.hstack([features_arr, padding])

        mlflow_payload = {
            "dataframe_split": {
                "columns": columns if columns else (feature_names[:expected_len] if feature_names else []),
                "data": rows,
            }
        }
        return features_arr, monitored_samples, mlflow_payload

    if "features" in payload:
        raw_features = payload["features"]
        features_arr = np.array(raw_features, dtype=float)
        if features_arr.ndim == 1:
            features_arr = features_arr.reshape(1, -1)

        monitored_samples = []
        for row in features_arr:
            sample = {}
            for pos, feat in enumerate(DEFAULT_MONITORED_FEATURES):
                idx = feature_names.index(feat) if feat in feature_names else pos
                if idx < len(row):
                    sample[feat] = float(row[idx])
            monitored_samples.append(sample)

        if features_arr.shape[1] < expected_len:
            padding = np.zeros((features_arr.shape[0], expected_len - features_arr.shape[1]))
            features_arr = np.hstack([features_arr, padding])

        cols = feature_names if len(feature_names) == features_arr.shape[1] else [
            f"f_{i}" for i in range(features_arr.shape[1])
        ]
        mlflow_payload = {
            "dataframe_split": {
                "columns": cols,
                "data": features_arr.tolist(),
            }
        }
        return features_arr, monitored_samples, mlflow_payload

    raise ValueError("Payload JSON harus memiliki key 'features' atau 'dataframe_split'")


def _run_inference(features_arr: np.ndarray, mlflow_payload: dict) -> Tuple[List[float], str]:
    """Run prediction via optional MODEL_SERVING_URL upstream or local model.pkl fallback."""
    if MODEL_SERVING_URL:
        try:
            resp = requests.post(MODEL_SERVING_URL, json=mlflow_payload, timeout=10)
            if resp.status_code == 200:
                preds = resp.json().get("predictions", [])
                if preds:
                    return [float(np.round(p, 2)) for p in preds], "mlflow-serving"
            logging.warning(
                "Upstream MODEL_SERVING_URL mengembalikan status %s, fallback ke model lokal.",
                resp.status_code,
            )
        except Exception as exc:
            logging.warning("Gagal menghubungi MODEL_SERVING_URL (%s), fallback ke model lokal.", exc)

    if model is None:
        raise RuntimeError("Model lokal belum dimuat dan upstream serving tidak tersedia.")

    predictions = model.predict(features_arr)
    return [float(np.round(p, 2)) for p in predictions], "local-model"


@app.after_request
def record_request_metrics(response):
    """Record request counters for monitored API endpoints."""
    endpoint = request.path
    if endpoint != "/metrics":
        REQUEST_COUNTER.labels(
            endpoint=endpoint,
            method=request.method,
            status=str(response.status_code),
        ).inc()
    return response


@app.route("/", methods=["GET"])
@app.route("/health", methods=["GET"])
def health():
    """Endpoint status kesehatan layanan inferensi dan service discovery."""
    mlflow_info = check_mlflow_status()
    db_info = check_db_status()
    is_healthy = model is not None and db_info["status"] == "connected"

    return jsonify({
        "status": "healthy" if is_healthy else "degraded",
        "service": "CS2 Skin Price Prediction API",
        "model": model_name,
        "features_count": len(feature_names),
        "observability": {
            "metrics_endpoint": "/metrics",
            "drift_endpoint": "/drift",
            "upstream_serving_url": MODEL_SERVING_URL or None,
        },
        "service_discovery": {
            "mlflow": mlflow_info,
            "database": db_info,
        },
    }), 200


@app.route("/metrics", methods=["GET"])
def metrics():
    """Expose Prometheus metrics in OpenMetrics/text exposition format."""
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)


@app.route("/drift", methods=["GET"])
def get_drift_status():
    """Return current sliding-window input feature statistics and drift status."""
    return jsonify(drift_monitor.get_report()), 200


@app.route("/drift/reset", methods=["POST"])
def reset_drift_status():
    """Reset the drift monitor sliding window for clean testing."""
    drift_monitor.reset()
    PREDICTION_PRICE_LAST.set(0.0)
    PREDICTION_PRICE_MEAN.set(0.0)
    sync_drift_gauges()
    return jsonify({"status": "reset", "drift": drift_monitor.get_report()}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """Endpoint inferensi harga skin CS2 dengan instrumentasi metrik & deteksi drift."""
    start_time = time.perf_counter()
    try:
        content = request.get_json(silent=True)
        if not isinstance(content, dict):
            PREDICTION_ERROR_COUNTER.labels(error_type="invalid_json").inc()
            return jsonify({
                "status": "error",
                "message": "Payload JSON tidak valid atau kosong.",
            }), 400

        expected_len = len(feature_names) if feature_names else 42
        try:
            features_arr, monitored_samples, mlflow_payload = _extract_monitored_rows(
                content, expected_len
            )
        except (ValueError, TypeError) as ve:
            PREDICTION_ERROR_COUNTER.labels(error_type="validation_error").inc()
            return jsonify({
                "status": "error",
                "message": str(ve),
            }), 400

        pred_list, backend_used = _run_inference(features_arr, mlflow_payload)
        latency_sec = time.perf_counter() - start_time
        INFERENCE_LATENCY.observe(latency_sec)

        for p_val in pred_list:
            PREDICTION_PRICE_HISTOGRAM.observe(p_val)
            PREDICTION_PRICE_LAST.set(p_val)

        rolling_mean_pred = drift_monitor.record_predictions(pred_list)
        if rolling_mean_pred is not None:
            PREDICTION_PRICE_MEAN.set(rolling_mean_pred)

        for sample in monitored_samples:
            drift_monitor.record_sample(sample)
        sync_drift_gauges()

        # Simpan log inferensi ke PostgreSQL
        conn = get_db_connection()
        if conn:
            try:
                with conn.cursor() as cur:
                    for p_val in pred_list:
                        cur.execute("""
                            INSERT INTO inference_logs (model_name, features_count, predicted_price, unit)
                            VALUES (%s, %s, %s, %s);
                        """, (model_name, expected_len, p_val, "IDR"))
                    conn.commit()
            except Exception as e:
                logging.warning("Gagal mencatat log inferensi: %s", str(e))
            finally:
                conn.close()

        return jsonify({
            "status": "success",
            "model": model_name,
            "backend": backend_used,
            "latency_ms": round(latency_sec * 1000.0, 2),
            "prediction": pred_list,
            "unit": "IDR",
        }), 200

    except Exception as e:
        INFERENCE_LATENCY.observe(time.perf_counter() - start_time)
        PREDICTION_ERROR_COUNTER.labels(error_type="inference_error").inc()
        logging.error("Gagal melakukan inferensi: %s", str(e))
        return jsonify({
            "status": "error",
            "message": str(e),
        }), 500


@app.route("/logs", methods=["GET"])
def get_logs():
    """Endpoint untuk audit dan pembuktian persistensi data PostgreSQL."""
    conn = get_db_connection()
    if not conn:
        return jsonify({"status": "error", "message": "Database disconnected"}), 503
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, timestamp, model_name, features_count, predicted_price, unit
                FROM inference_logs ORDER BY id DESC LIMIT 10;
            """)
            rows = cur.fetchall()
            logs = [
                {
                    "id": r[0],
                    "timestamp": r[1].isoformat() if hasattr(r[1], "isoformat") else str(r[1]),
                    "model": r[2],
                    "features_count": r[3],
                    "predicted_price": r[4],
                    "unit": r[5],
                }
                for r in rows
            ]
            return jsonify({
                "status": "success",
                "total_logs_returned": len(logs),
                "logs": logs,
            }), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        conn.close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
