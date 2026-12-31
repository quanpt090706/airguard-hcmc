"""Tính chỉ số trên Test để so sánh các model cùng mẫu."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from airguard.evaluation.intervals import interval_coverage

METRIC_COLUMNS = [
    "station", "model", "horizon", "pollutant", "mae", "rmse", "r2",
    "coverage", "n",
]


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Tính ba chỉ số hồi quy để các model dùng cùng cách chấm."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Gộp Test theo trạm, model, mốc và chất; trạm 0 là tổng sáu trạm."""
    test = predictions.loc[predictions.split.eq("test")].copy()
    if test.empty:
        raise ValueError("Không có dự báo Test để chấm điểm")
    all_stations = test.assign(station=0)
    rows = []
    groups = pd.concat([test, all_stations], ignore_index=True).groupby(
        ["station", "model", "horizon", "pollutant"], sort=True
    )
    for key, part in groups:
        scores = regression_metrics(part.y_true, part.y_pred)
        coverage = float("nan")
        if {"low", "high"}.issubset(part.columns):
            if part[["low", "high"]].notna().all().all():
                coverage = interval_coverage(part.y_true, part.low, part.high)
        rows.append({
            **dict(zip(("station", "model", "horizon", "pollutant"), key)),
            **scores, "coverage": coverage, "n": len(part),
        })
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def error_by_hour(predictions: pd.DataFrame) -> pd.DataFrame:
    """Sai số RF kết hợp theo giờ đích địa phương để thấy chu kỳ trong ngày."""
    test = predictions.loc[
        predictions.split.eq("test") & predictions.model.eq("rf_blend")
    ].copy()
    if test.empty:
        raise ValueError("Không có dự báo rf_blend trên Test")
    target_time = test.issued_at + pd.to_timedelta(test.horizon, unit="h")
    test["hour"] = target_time.dt.tz_convert("Asia/Ho_Chi_Minh").dt.hour
    test["absolute_error"] = (test.y_true - test.y_pred).abs()
    result = test.groupby(["horizon", "pollutant", "hour"], as_index=False).agg(
        mae=("absolute_error", "mean"), n=("absolute_error", "size")
    )
    return result[["horizon", "pollutant", "hour", "mae", "n"]]
