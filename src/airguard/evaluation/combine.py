"""Đọc dự báo từng thành viên và kiểm tra cùng một bộ nhãn."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from airguard.config import MODELS

FORECAST_KEYS = ["station", "issued_at", "horizon", "pollutant", "split"]
PREDICTION_COLUMNS = [*FORECAST_KEYS, "model", "y_true", "y_pred"]


def load_predictions(processed: Path) -> pd.DataFrame:
    """Ghép dự báo của ba thành viên; dừng nếu thiếu file đầu vào."""
    paths = [
        (processed / "tree_predictions.parquet", "tree", "python -m airguard.models.train_trees"),
        (processed / "regression_predictions.parquet", "regression", "python -m airguard.models.train_regression"),
        (processed / "linear_predictions.parquet", "linear", "python -m airguard.models.linear_baseline --test"),
    ]
    frames = []
    for path, source, command in paths:
        if not path.exists():
            if source == "linear":
                command = "python -m airguard.models.linear_baseline rồi " + command
            raise FileNotFoundError(f"Thiếu file dự báo {source}: {path}; tạo bằng {command}")
        frame = pd.read_parquet(path)
        if source == "tree":
            frame = frame.drop(columns=["low", "high"], errors="ignore")
        frames.append(frame[PREDICTION_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def check_model_names(predictions: pd.DataFrame) -> None:
    """Báo đủ tên model thiếu, lạ và trống trong một lỗi."""
    names = predictions["model"]
    blank = names.isna() | names.astype("string").str.strip().eq("").fillna(True)
    actual = set(names.loc[~blank].astype(str))
    missing, unknown = set(MODELS) - actual, actual - set(MODELS)
    if blank.any() or missing or unknown:
        parts = []
        if missing:
            parts.append(f"thiếu {', '.join(sorted(missing))}")
        if unknown:
            parts.append(f"lạ {', '.join(sorted(unknown))}")
        if blank.any():
            parts.append(f"trống {int(blank.sum())} dòng")
        raise ValueError(f"Tên model không khớp cấu hình: {'; '.join(parts)}")


def check_same_keys(predictions: pd.DataFrame, truth: pd.DataFrame) -> None:
    """Mỗi model phải có đúng khóa truth, nhãn khớp và dự báo hữu hạn."""
    check_model_names(predictions)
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
