"""Cửa duy nhất để giao diện lấy dữ liệu.

Các trang chỉ gọi hàm ở đây, không tự đọc file hay gọi model. File kết quả lưu
giờ kèm múi giờ TP.HCM; giao diện dùng giờ không kèm múi giờ nên bỏ múi giờ ở đây.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from airguard.config import HORIZONS, POLLUTANTS
from airguard.data.anomalies import fit_thresholds, observations_as_of

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
OBSERVATIONS_FILE = ROOT / "data" / "processed" / "observations.parquet"
PREDICTIONS_FILE = ROOT / "reports" / "predictions.parquet"
METRICS_FILE = ROOT / "reports" / "metrics.csv"

# Giờ phát đầu và cuối của tập Test, giống nhau ở mọi trạm để đổi trạm không mất
# ngày đang chọn. Dừng ở 26/07 vì nhãn +24 giờ phải còn nằm trong Test.
FIRST_ISSUE = pd.Timestamp("2021-06-01 00:00")
LAST_ISSUE = pd.Timestamp("2021-07-26 23:00")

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
JOURNEY_FILE = ROOT / "app" / "journey" / "journey.html"


def missing_files() -> list[str]:
    """Các file dashboard cần mà máy này chưa tạo."""
    processed = ["observations.parquet", "inputs.parquet", "samples.parquet", "metadata.json", "baselines.parquet"]
    names = [f"data/processed/{name}" for name in processed]
    names += ["reports/predictions.parquet", "reports/metrics.csv", "reports/intervals.csv"]
    names += ["models/tree_manifest.json"]
    names += ["models/linear.json"]
    for horizon in HORIZONS:
        names += [f"models/{model}_{horizon}h.joblib" for model in ("tree_multi", "rf_multi", "ridge", "lasso")]
        names += [f"models/{model}_{horizon}h_{p}.joblib" for model in ("rf_single", "svr") for p in POLLUTANTS]
    return [name for name in names if not (ROOT / name).is_file()]


@st.cache_data(show_spinner=False)
def jump_thresholds() -> dict[str, tuple[float, float]]:
    """Ngưỡng tăng vọt của từng chất, chỉ học từ Train."""
    return fit_thresholds(pd.read_parquet(OBSERVATIONS_FILE))


@st.cache_data(show_spinner=False)
def observations(station: int) -> pd.DataFrame:
    """Số đo và thời tiết theo giờ của một trạm."""
    rows = pd.read_parquet(OBSERVATIONS_FILE)
    rows = rows[rows["station"] == station].reset_index(drop=True)
    rows["time"] = rows["time"].dt.tz_localize(None)
    return rows[OBSERVATION_COLUMNS]


@st.cache_data(show_spinner=False)
def forecasts(station: int) -> pd.DataFrame:
    """Dự báo của RF kết hợp tại mọi giờ Test có đủ dữ liệu."""
    rows = pd.read_parquet(PREDICTIONS_FILE)
    rows = rows[rows["station"] == station].reset_index(drop=True)
    rows["issued_at"] = rows["issued_at"].dt.tz_localize(None)
    return rows[FORECAST_COLUMNS]


@st.cache_data(show_spinner=False)
def metrics() -> pd.DataFrame:
    """Kết quả của mọi model trên tập Test."""
    return pd.read_csv(METRICS_FILE)[METRIC_COLUMNS]


def journey_page() -> str:
    """Bài trình bày sáu chặng do ``app/journey/build.py`` dựng sẵn. Trang tự theo nền sáng hoặc tối của app."""
    return JOURNEY_FILE.read_text(encoding="utf-8").replace("<body>", '<body class="embed">', 1)


def issue_times(station: int) -> pd.DatetimeIndex:
    """Các giờ có dự báo, tăng dần."""
    return pd.DatetimeIndex(forecasts(station)["issued_at"].unique()).sort_values()


def nearest_issue_time(station: int, moment: pd.Timestamp) -> pd.Timestamp:
    """Giờ có dự báo gần ``moment`` nhất."""
    times = issue_times(station)
    return times[abs(times - moment).argmin()]


def history(station: int, now: pd.Timestamp, hours: int = 24) -> pd.DataFrame:
    """Số đo từ ``now - hours`` đến ``now``, không có dữ liệu sau ``now``.

    Cờ nghi lỗi trong file dùng cả số đo giờ sau. Tại ``now`` chưa có số đó, nên
    ``observations_as_of`` đổi cờ của giờ cuối thành "cần kiểm tra".
    """
    obs = observations(station).assign(station=station)
    recent = obs[obs["time"].between(now - pd.Timedelta(hours=hours), now)]
    return observations_as_of(recent, now, jump_thresholds())[OBSERVATION_COLUMNS]


def forecast_at(station: int, issued_at: pd.Timestamp) -> pd.DataFrame:
    """Chín dự báo (3 chất x 3 mốc) phát hành lúc ``issued_at``."""
    rows = forecasts(station)
    return rows[rows["issued_at"] == issued_at]
