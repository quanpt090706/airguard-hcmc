"""Làm sạch và đưa số đo về lưới giờ. Phụ trách: thành viên 1."""

from __future__ import annotations

import pandas as pd


def to_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Đưa số đo của từng trạm về lưới theo giờ liên tục.

    Vào: bảng đã load. Ra: mỗi trạm có đủ mọi giờ, giờ thiếu là dòng NaN.
    """
    raise NotImplementedError


def fill_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Điền đầu vào thiếu bằng giá trị gần nhất trước đó (forward fill).

    Vào: bảng theo lưới giờ. Ra: bảng với đầu vào đã điền.
    Không điền nhãn: giá trị tương lai thiếu vẫn để NaN để bỏ ở bước chia tập.
    """
    raise NotImplementedError
