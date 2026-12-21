"""Cửa duy nhất để giao diện lấy dữ liệu.

Hiện mọi hàm trả về số liệu minh họa từ ``mock``. Khi có kết quả thật, đặt
``IS_MOCK = False`` và đổi phần thân các hàm sang đọc file; giữ nguyên tên cột
thì không phải sửa trang nào.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

import streamlit as st
from utils import mock

IS_MOCK = True

OBSERVATION_COLUMNS = [
    "time", "pm25", "no2", "o3", "temperature", "humidity", "wind_speed", "rain",
    "anomaly",  # Khóa của chất bị nghi lỗi cảm biến, chuỗi rỗng nếu bình thường
    "anomaly_reason",
]  # fmt: skip
FORECAST_COLUMNS = [
    "issued_at", "horizon", "pollutant", "value", "low", "high",
    "baseline",  # Dự báo của mốc "giữ số hiện tại"
]  # fmt: skip
METRIC_COLUMNS = [
    "station",  # 0 là gộp mọi trạm
    "model", "horizon", "pollutant", "mae", "rmse", "r2",
    "coverage",  # Tỉ lệ 0-1 giá trị thật nằm trong khoảng dao động; chỉ model chính có
    "n",  # Số mẫu kiểm thử
]  # fmt: skip
WHAT_IF_COLUMNS = ["pollutant", "base", "value"]

# Các điều kiện chỉnh được ở trang Thử tay; khóa là tên cột trong ``observations``.
CONDITIONS = ("pm25", "wind_speed", "rain", "temperature", "humidity")


@st.cache_data(show_spinner=False)
def observations(station: int) -> pd.DataFrame:
    """Số đo và thời tiết theo giờ. Sau này: data/processed/observations.parquet."""
    return mock.observations(station)[OBSERVATION_COLUMNS]


@st.cache_data(show_spinner=False)
def forecasts(station: int) -> pd.DataFrame:
    """Dự báo của model chính tại mọi giờ. Sau này: reports/predictions.parquet."""
    return mock.forecasts(station)[FORECAST_COLUMNS]


@st.cache_data(show_spinner=False)
def metrics() -> pd.DataFrame:
    """Kết quả trên tập Test. Sau này: reports/metrics.csv."""
    return mock.metrics()[METRIC_COLUMNS]


def what_if(
    station: int,
    issued_at: pd.Timestamp,
    horizon: int,
    conditions: Mapping[str, float],
) -> pd.DataFrame:
    """Dự báo gốc và dự báo khi đổi ``conditions``. Sau này: gọi model trong models/."""
    return mock.what_if(station, issued_at, horizon, conditions)[WHAT_IF_COLUMNS]


# Các hàm dưới đây chỉ lọc từ bốn hàm trên, không cần sửa khi đổi nguồn.


def issue_times(station: int) -> pd.DatetimeIndex:
    """Các giờ có dự báo, tăng dần."""
    return pd.DatetimeIndex(forecasts(station)["issued_at"].unique()).sort_values()


def history(station: int, now: pd.Timestamp, hours: int = 24) -> pd.DataFrame:
    """Số đo từ ``now - hours`` đến ``now``, không có dữ liệu sau ``now``."""
    obs = observations(station)
    return obs[obs["time"].between(now - pd.Timedelta(hours=hours), now)]


def forecast_at(station: int, issued_at: pd.Timestamp) -> pd.DataFrame:
    """Chín dự báo (3 chất x 3 mốc) phát hành lúc ``issued_at``."""
    rows = forecasts(station)
    return rows[rows["issued_at"] == issued_at]
