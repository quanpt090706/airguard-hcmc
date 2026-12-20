"""Đọc dữ liệu HealthyAir gốc. Phụ trách: thành viên 1."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_healthyair(path: Path) -> pd.DataFrame:
    """Đọc CSV HealthyAir thành bảng theo trạm và giờ.

    Vào: đường dẫn CSV trong data/raw/healthyair/.
    Ra: DataFrame có station, time, pm25, no2, o3. Cột date có dạng ngày-tháng-năm,
    phải truyền định dạng tường minh khi parse, không để pandas tự đoán.
    """
    raise NotImplementedError
