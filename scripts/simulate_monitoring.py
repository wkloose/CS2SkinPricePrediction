#!/usr/bin/env python3
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.train import preprocess_data


def build_base_rows(data_path: str):
    df = pd.read_csv(data_path)
    X_train, _, _, _, cols = preprocess_data(df)
    return X_train.reset_index(drop=True), list(cols)


def run_phase(
    api_url: str,
    rows_df: pd.DataFrame,
    cols: list,
    count: int,
    delay: float,
    shift: bool = False,
):
    latencies = []
    predictions = []
    success = 0
    errors = 0

    for i in range(count):
        row_series = rows_df.iloc[i % len(rows_df)].copy()
        if shift:
            if "volume_clean" in row_series.index:
                row_series["volume_clean"] = float(row_series["volume_clean"]) + 2200.0
            if "price_ma_3d" in row_series.index:
                row_series["price_ma_3d"] = float(row_series["price_ma_3d"]) * 6.0 + 2500000.0
            if "price_ma_7d" in row_series.index:
                row_series["price_ma_7d"] = float(row_series["price_ma_7d"]) * 6.5 + 2800000.0

        payload = {
            "dataframe_split": {
                "columns": cols,
                "data": [row_series.tolist()],
            }
        }
        try:
            resp = requests.post(f"{api_url}/predict", json=payload, timeout=15)
            if resp.status_code == 200:
                body = resp.json()
                success += 1
                if "latency_ms" in body:
                    latencies.append(float(body["latency_ms"]))
                if body.get("prediction"):
                    predictions.append(float(body["prediction"][0]))
            else:
                errors += 1
        except Exception:
            errors += 1

        if delay > 0:
            time.sleep(delay)

    return {
        "success": success,
        "errors": errors,
        "p50_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "mean_pred": float(np.mean(predictions)) if predictions else 0.0,
    }


def send_invalid_requests(api_url: str, count: int, delay: float) -> int:
    err_responses = 0
    for _ in range(count):
        try:
            resp = requests.post(f"{api_url}/predict", json={"invalid_payload": True}, timeout=10)
            if resp.status_code >= 400:
                err_responses += 1
        except Exception:
            err_responses += 1
        if delay > 0:
            time.sleep(delay)
    return err_responses


def print_drift_table(title: str, report: dict) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(
        f"Samples: {report['sample_count']} | Overall Drift: {report['overall_drift_detected']} | "
        f"Drifted: {report['drifted_features']}"
    )
    print(f"{'Feature':<16} {'BaselineMean':>14} {'CurrentMean':>14} {'Z-Score':>10} {'ShiftRatio':>12} {'Drift':>8}")
    print("-" * 78)
    for feat, st in report["features"].items():
        print(
            f"{feat:<16} {st['baseline_mean']:>14.2f} {st['current_mean']:>14.2f} "
            f"{st['z_score']:>10.4f} {st['mean_shift_ratio']:>12.4f} {str(st['drift_detected']):>8}"
        )


def main():
    parser = argparse.ArgumentParser(description="Simulate normal and drift traffic for observability")
    parser.add_argument("--api-url", type=str, default="http://localhost:5000")
    parser.add_argument("--data-path", type=str, default="data/processed/cs2_market_features.csv")
    parser.add_argument("--normal-requests", type=int, default=35)
    parser.add_argument("--error-requests", type=int, default=2)
    parser.add_argument("--drift-requests", type=int, default=30)
    parser.add_argument("--delay", type=float, default=0.35)
    args = parser.parse_args()

    rows_df, cols = build_base_rows(args.data_path)

    requests.post(f"{args.api_url}/drift/reset", timeout=10).raise_for_status()

    normal_stats = run_phase(
        args.api_url, rows_df, cols, args.normal_requests, args.delay, shift=False
    )
    err_cnt = send_invalid_requests(args.api_url, args.error_requests, args.delay)
    normal_drift = requests.get(f"{args.api_url}/drift", timeout=10).json()
    print_drift_table("PHASE 1: NORMAL TRAFFIC", normal_drift)

    drift_stats = run_phase(
        args.api_url, rows_df, cols, args.drift_requests, args.delay, shift=True
    )
    drift_report = requests.get(f"{args.api_url}/drift", timeout=10).json()
    print_drift_table("PHASE 2: DRIFT SIMULATION", drift_report)

    print("=" * 78)
    print("PHASE SUMMARY (PHASE 1 vs PHASE 2)")
    print("=" * 78)
    print(f"{'Metric':<28} {'Phase 1 (Normal)':>22} {'Phase 2 (Drift)':>22}")
    print("-" * 78)
    p1_se = f"{normal_stats['success']} / {err_cnt}"
    p2_se = f"{drift_stats['success']} / {drift_stats['errors']}"
    print(f"{'Success / Errors':<28} {p1_se:>22} {p2_se:>22}")
    print(f"{'Latency p50 (ms)':<28} {normal_stats['p50_ms']:>22.2f} {drift_stats['p50_ms']:>22.2f}")
    print(f"{'Latency p95 (ms)':<28} {normal_stats['p95_ms']:>22.2f} {drift_stats['p95_ms']:>22.2f}")
    print(f"{'Mean Prediction (IDR)':<28} {normal_stats['mean_pred']:>22.2f} {drift_stats['mean_pred']:>22.2f}")
    print(f"{'Overall Drift Detected':<28} {str(normal_drift['overall_drift_detected']):>22} {str(drift_report['overall_drift_detected']):>22}")
    print("=" * 78)


if __name__ == "__main__":
    main()
