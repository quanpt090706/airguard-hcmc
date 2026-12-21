"""Chia tập và chuẩn hóa theo thời gian. Phụ trách: thành viên 1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from sklearn.preprocessing import StandardScaler


def time_split(
    df: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia Train, Validation, Test theo thời gian.

    Vào: bảng mẫu có cột thời gian, hai mốc cắt. Ra: ba bảng theo thứ tự thời gian.
    Bỏ các mẫu có nhãn rơi sang tập kế tiếp để không rò rỉ thông tin.
    """
    raise NotImplementedError


def fit_scaler(train: pd.DataFrame) -> StandardScaler:
    """Học tham số chuẩn hóa chỉ trên tập Train.

    Vào: tập Train. Ra: scaler đã fit, áp dụng cho cả ba nhãn để không chất nào lấn át chất khác.
    """
    raise NotImplementedError
