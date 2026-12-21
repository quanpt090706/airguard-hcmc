"""Tải và ghép thời tiết Open-Meteo. Phụ trách: thành viên 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def download_open_meteo(station_id: int, start: str, end: str, out_dir: Path) -> Path:
    """Tải thời tiết lịch sử theo tọa độ trạm và khoảng thời gian quan trắc.

    Vào: mã trạm, ngày đầu và ngày cuối, thư mục lưu.
    Ra: đường dẫn file đã lưu trong data/raw/open_meteo/.
    """
    raise NotImplementedError


def merge_weather(obs: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Ghép thời tiết vào số đo theo trạm và giờ.

    Vào: số đo và thời tiết cùng lưới giờ. Ra: bảng có thêm cột thời tiết.
    Chỉ forward fill các đầu vào, không dùng dữ liệu sau giờ hiện tại.
    """
    raise NotImplementedError
