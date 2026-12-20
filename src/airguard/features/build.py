"""Tạo đặc trưng và nhãn cho từng mốc dự báo trong ``config.HORIZONS``. Phụ trách: thành viên 1."""

from __future__ import annotations

import pandas as pd


def build_features(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Tạo đặc trưng từ 24 giờ gần nhất và nhãn cho từng mốc.

    Vào: bảng theo lưới giờ, các mốc dự báo. Ra: một dòng cho mỗi (trạm, giờ phát hành).
    Đặc trưng chỉ dùng dữ liệu đến giờ hiện tại. Nhãn thiếu giữ NaN, không điền.
    Học chung và học riêng dùng cùng các mẫu này.
    """
    raise NotImplementedError
