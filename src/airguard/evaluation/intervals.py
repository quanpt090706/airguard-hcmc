"""Hiệu chỉnh khoảng sai số chỉ bằng phần Validation dành cho hiệu chỉnh."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from airguard.config import INTERVAL_LEVEL
from airguard.models.train_trees import BLEND_SELECTION_END


def fit_interval_width(val_errors: pd.Series, level: float = INTERVAL_LEVEL) -> float:
    """Lấy phân vị sai số tuyệt đối theo hạng conformal hữu hạn mẫu."""
    errors = np.sort(np.abs(val_errors.to_numpy(dtype=float)))
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Sai số Validation phải có giá trị hữu hạn")
    if not 0 < level < 1:
        raise ValueError("Mức khoảng phải nằm giữa 0 và 1")
    # Cộng 1 để bù mẫu kế tiếp chưa quan sát trong phân vị conformal.
    rank = min(len(errors), math.ceil((len(errors) + 1) * level))
    return float(errors[rank - 1])


def apply_interval(pred: pd.Series, width: float) -> tuple[pd.Series, pd.Series]:
    """Tạo cận không âm quanh dự báo, giữ nguyên chỉ mục đầu vào."""
    if width < 0 or not np.isfinite(width):
        raise ValueError("Độ rộng khoảng phải hữu hạn và không âm")
    return (pred - width).clip(lower=0), pred + width


def interval_coverage(y_true: pd.Series, low: pd.Series, high: pd.Series) -> float:
    """Tính tỉ lệ phủ, tính cả giá trị đúng bằng cận khoảng."""
    if not (len(y_true) == len(low) == len(high)):
        raise ValueError("Nhãn và hai cận phải có cùng số dòng")
    return float(((low <= y_true) & (y_true <= high)).mean())


def add_intervals(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gắn khoảng cho mọi model bằng sai số Validation cuối kỳ."""
    result = predictions.copy()
    result["low"] = np.nan
    result["high"] = np.nan
    widths = []
    for (model, horizon, pollutant), group in result.groupby(
        ["model", "horizon", "pollutant"], sort=True
    ):
        calibration = group.loc[
            group.split.eq("validation") & group.issued_at.ge(BLEND_SELECTION_END)
        ]
        width = fit_interval_width(calibration.y_true - calibration.y_pred)
        selected = (
            result.model.eq(model)
            & result.horizon.eq(horizon)
            & result.pollutant.eq(pollutant)
        )
        low, high = apply_interval(result.loc[selected, "y_pred"], width)
        result.loc[selected, "low"] = low
        result.loc[selected, "high"] = high
        widths.append({
            "model": model, "horizon": horizon, "pollutant": pollutant,
            "width": width,
        })
    return result, pd.DataFrame(widths, columns=["model", "horizon", "pollutant", "width"])
