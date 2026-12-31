"""Đọc dự báo từng thành viên và kiểm tra cùng một bộ nhãn."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FORECAST_KEYS = ["station", "issued_at", "horizon", "pollutant", "split"]
PREDICTION_COLUMNS = [*FORECAST_KEYS, "model", "y_true", "y_pred"]


def load_predictions(processed: Path) -> pd.DataFrame:
    """Ghép ba file thành viên; linear có thể chưa được bàn giao."""
    paths = [
        (processed / "tree_predictions.parquet", "tree"),
        (processed / "regression_predictions.parquet", "regression"),
    ]
    frames = []
    for path, source in paths:
        if not path.exists():
            raise FileNotFoundError(f"Thiếu file dự báo {source}: {path}")
        frame = pd.read_parquet(path)
        if source == "tree":
            frame = frame.drop(columns=["low", "high"], errors="ignore")
        frames.append(frame[PREDICTION_COLUMNS])
    linear_path = processed / "linear_predictions.parquet"
    if linear_path.exists():
        frames.append(pd.read_parquet(linear_path)[PREDICTION_COLUMNS])
    else:
        print("Bỏ qua linear_predictions.parquet vì file chưa có.")
    return pd.concat(frames, ignore_index=True)


def check_same_keys(predictions: pd.DataFrame, truth: pd.DataFrame) -> None:
    """Mỗi model phải có đúng khóa truth, nhãn khớp và dự báo hữu hạn."""
    for model, part in predictions.groupby("model", sort=True):
        if part.duplicated(FORECAST_KEYS).any():
            raise ValueError(f"{model}: có khóa dự báo trùng")
        expected = truth[FORECAST_KEYS + ["y_true"]]
        if expected.duplicated(FORECAST_KEYS).any():
            raise ValueError(f"{model}: truth có khóa trùng")
        actual_index = pd.MultiIndex.from_frame(part[FORECAST_KEYS])
        expected_index = pd.MultiIndex.from_frame(expected[FORECAST_KEYS])
        if len(actual_index.difference(expected_index)):
            raise ValueError(f"{model}: có khóa thừa")
        if len(expected_index.difference(actual_index)):
            raise ValueError(f"{model}: thiếu khóa truth")
        joined = part.merge(
            expected, on=FORECAST_KEYS, how="left", suffixes=("", "_truth"),
            validate="one_to_one",
        )
        if not np.isclose(
            joined.y_true.to_numpy(), joined.y_true_truth.to_numpy(), equal_nan=False
        ).all():
            raise ValueError(f"{model}: y_true không khớp truth")
        if not np.isfinite(part.y_pred.to_numpy(dtype=float)).all():
            raise ValueError(f"{model}: y_pred không hữu hạn")
