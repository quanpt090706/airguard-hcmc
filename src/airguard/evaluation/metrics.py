"""Đo MAE, RMSE, R² trên cùng mẫu kiểm thử. Phụ trách: thành viên 3."""

from __future__ import annotations

import pandas as pd


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Tính MAE, RMSE và R² cho một chất và một mốc.

    Vào: giá trị thật và dự báo trên tập Test. Ra: dict có mae, rmse, r2.
    Mọi model phải được đo trên cùng mẫu Test.
    """
    raise NotImplementedError


def build_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Gộp kết quả mọi model thành bảng metrics.csv.

    Vào: bảng dự báo Test có model, station, horizon, pollutant, y_true, y_pred.
    Ra: bảng đúng METRIC_COLUMNS, kèm cột n là số mẫu Test.
    """
    raise NotImplementedError
