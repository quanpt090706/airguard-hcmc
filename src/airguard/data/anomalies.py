"""Phát hiện và loại số đo lỗi cảm biến. Phụ trách: thành viên 1."""

from __future__ import annotations

import pandas as pd


def flag_sensor_faults(df: pd.DataFrame) -> pd.DataFrame:
    """Gắn cờ số đo nghi lỗi cảm biến.

    Vào: bảng số đo theo giờ. Ra: bảng có cột anomaly (khóa chất, chuỗi rỗng nếu bình thường)
    và anomaly_reason. Đỉnh ô nhiễm thật không bị gắn cờ.
    """
    raise NotImplementedError


def mask_faulty(df: pd.DataFrame) -> pd.DataFrame:
    """Đặt số đo đã gắn cờ lỗi về NaN.

    Vào: bảng đã có cờ. Ra: bảng với giá trị lỗi là NaN, các cột khác giữ nguyên.
    """
    raise NotImplementedError
