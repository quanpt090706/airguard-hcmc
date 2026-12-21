"""Khoảng dao động cho dự báo. Phụ trách: thành viên 3."""

from __future__ import annotations

import pandas as pd

from airguard.config import INTERVAL_LEVEL


def fit_interval_width(val_errors: pd.Series, level: float = INTERVAL_LEVEL) -> float:
    """Tính độ rộng khoảng dao động từ sai số trên tập Validation.

    Vào: sai số dự báo trên Validation, mức tin cậy. Ra: nửa độ rộng khoảng.
    Không dùng Test để tính khoảng.
    """
    raise NotImplementedError


def apply_interval(pred: pd.Series, width: float) -> tuple[pd.Series, pd.Series]:
    """Tạo cận dưới và cận trên quanh dự báo.

    Vào: dự báo và độ rộng đã tính. Ra: (low, high) cùng chỉ mục với dự báo.
    """
    raise NotImplementedError


def interval_coverage(y_true: pd.Series, low: pd.Series, high: pd.Series) -> float:
    """Tỉ lệ giá trị thật nằm trong khoảng trên tập Test.

    Vào: giá trị thật và hai cận. Ra: số trong khoảng 0-1.
    """
    raise NotImplementedError
