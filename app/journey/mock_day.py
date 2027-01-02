"""Ngày đo mô phỏng cho trang Thử tay: chỉ số đầu vào là dựng sẵn, mọi bước sau chạy bằng code và model thật.

24 giờ này cố ý gặp đủ ba trường hợp mà bước làm sạch phải phân biệt:
một giờ trống cả ba chất (02:00), một lỗi cảm biến (14:00) và một đỉnh PM2.5 được giữ lại (20:00).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from airguard import journey
from airguard.config import HORIZONS
from airguard.data.anomalies import fit_thresholds, flag_sensor_faults
from airguard.data.clean import model_tables
from airguard.data.load import TIMEZONE
from airguard.features.build import build_features
from airguard.models.baselines import persistence_forecast, same_hour_forecast

STATION = 4  # Model cần biết trạm, nên ngày mô phỏng được đặt tại trạm 4.
ISSUED_AT = pd.Timestamp("2021-06-16 08:00", tz=TIMEZONE)  # Chỉ để chạy code, giao diện không ghi ngày này.
DAY = {  # 09:00 hôm qua tới 08:00 hôm nay
    "pm25": [24.6, 23.1, 21.8, 20.7, 21.4, 63.8, 22.6, 24.2, 26.9, 30.3, 34.1, 71.2,
             46.5, 33.8, 29.4, 26.2, 25.1, None, 23.7, 24.5, 26.8, 30.2, 34.9, 38.4],
    "no2": [24.0, 12.5, 9.8, 7.6, 10.2, 18.9, 31.5, 44.2, 58.7, 72.3, 76.8, 74.1,
            70.6, 68.2, 66.9, 65.1, 64.4, None, 63.7, 66.2, 70.8, 74.5, 61.3, 39.6],
    "o3": [51.2, 47.6, 55.3, 68.9, 82.4, 95.1, 101.7, 96.3, 88.5, 81.2, 77.9, 74.6,
           72.3, 71.5, 70.8, 70.1, 69.6, None, 68.2, 67.5, 66.9, 64.3, 60.8, 57.4],
    "temperature": [29.4, 30.6, 31.3, 32.1, 32.8, 33.0, 32.2, 30.1, 28.9, 28.4, 28.0, 27.7,
                    27.5, 27.3, 27.1, 26.9, 26.7, 26.6, 26.4, 26.2, 26.1, 26.3, 27.2, 28.1],
    "humidity": [76, 70, 67, 63, 60, 59, 65, 78, 84, 85, 86, 87, 88, 88, 89, 89, 90, 90, 91, 92, 92, 91, 87, 82],
    "wind_speed": [2.4, 2.6, 2.7, 2.5, 2.3, 2.6, 3.1, 3.4, 2.6, 1.9, 1.3, 0.9,
                   1.0, 1.2, 1.4, 1.5, 1.6, 1.5, 1.3, 1.1, 0.9, 0.8, 0.7, 0.6],
    "rain": [0.0] * 6 + [0.4, 3.8, 1.2] + [0.0] * 15,
}


def observations() -> pd.DataFrame:
    """Hai ngày bình thường trước đó (cho số cùng giờ hôm trước) rồi tới ngày mô phỏng."""
    day = pd.DataFrame(DAY)
    usual = day.copy()
    usual.loc[[5, 11], "pm25"] = None
    usual = usual.interpolate()
    pollutants = ["pm25", "no2", "o3"]
    earlier = [usual.assign(**{p: (usual[p] * k).round(1) for p in pollutants}) for k in (1.06, 0.95)]
    rows = pd.concat([*earlier, day], ignore_index=True)
    rows.insert(0, "station", STATION)
    rows.insert(1, "time", pd.date_range(end=ISSUED_AT, periods=len(rows), freq="h"))
    return rows


def tables(root: Path) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """Chạy ngày mô phỏng qua đúng các bước của nhóm, với ngưỡng đã học từ Train thật."""
    thresholds = fit_thresholds(pd.read_parquet(root / "data" / "processed" / "hourly_weather.parquet"))
    flagged = flag_sensor_faults(observations(), thresholds)
    inputs, labels = model_tables(flagged)
    sample = build_features(inputs, HORIZONS, labels=labels).set_index("issued_at", drop=False).loc[ISSUED_AT]
    if not sample.ready:
        raise ValueError("Ngày mô phỏng chưa đủ 24 giờ đầu vào")
    baselines = pd.concat([persistence_forecast(flagged, HORIZONS), same_hour_forecast(flagged, HORIZONS)])
    return {"observations.parquet": flagged, "inputs.parquet": inputs, "baselines.parquet": baselines}, sample


@contextmanager
def served(root: Path):
    """Trong khối này, ``airguard.journey`` đọc ngày mô phỏng thay cho file số đo; model và scaler vẫn là thật."""
    files, sample = tables(root)
    with (
        patch.object(journey, "_processed", lambda _root, name: files[name]),
        patch.object(journey, "find_sample", lambda *_: sample),
    ):
        yield
