"""Mô hình cơ sở: giữ số hiện tại, số cùng giờ và Linear Regression. Phụ trách: thành viên 1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from sklearn.linear_model import LinearRegression


def persistence_forecast(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Dự báo giữ nguyên số đo hiện tại cho mọi mốc.

    Vào: bảng theo lưới giờ, các mốc. Ra: dự báo cho từng (trạm, giờ, mốc, chất).
    Chỉ dùng số đo đến giờ hiện tại.
    """
    raise NotImplementedError


def same_hour_forecast(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Dự báo bằng số đo cùng giờ của ngày gần nhất đã có.

    Vào: bảng theo lưới giờ, các mốc. Ra: dự báo cùng định dạng persistence_forecast.
    Dùng cùng mẫu với các model khác.
    """
    raise NotImplementedError


def fit_linear_regression(X_train: pd.DataFrame, y_train: pd.DataFrame) -> LinearRegression:
    """Huấn luyện Linear Regression đa đầu ra trên tập Train đã chuẩn hóa.

    Vào: đặc trưng và nhãn của Train. Ra: model đã fit. Không điền nhãn thiếu.
    """
    raise NotImplementedError
