"""Cửa duy nhất để giao diện lấy dữ liệu.

Các trang chỉ gọi hàm ở đây, không tự đọc file hay gọi model. File kết quả lưu
giờ kèm múi giờ TP.HCM; giao diện dùng giờ không kèm múi giờ nên bỏ múi giờ ở đây.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
from airguard.config import HORIZONS, POLLUTANTS
from airguard.data.anomalies import fit_thresholds, observations_as_of
from airguard.journey import (
    cleaned_day,
    feature_rows,
    final_result,
    find_fault_example,
    model_guesses,
    raw_day,
    scaled_rows,
)

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
OBSERVATIONS_FILE = ROOT / "data" / "processed" / "observations.parquet"
PREDICTIONS_FILE = ROOT / "reports" / "predictions.parquet"
METRICS_FILE = ROOT / "reports" / "metrics.csv"
SAMPLES_FILE = ROOT / "data" / "processed" / "samples.parquet"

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
WHAT_IF_COLUMNS = ["pollutant", "base", "value"]

# Các điều kiện chỉnh được ở trang Thử tay; khóa là tên cột trong ``observations``.
CONDITIONS = ("pm25", "wind_speed", "rain", "temperature", "humidity")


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
def train_ranges(station: int) -> dict[str, tuple[float, float]]:
    """Khoảng min–max của các biến theo mẫu Train tại một trạm."""
    rows = pd.read_parquet(SAMPLES_FILE)
    rows = rows.loc[rows.station.eq(station) & rows.split.eq("train")]
    return {name: (float(rows[name].min()), float(rows[name].max())) for name in CONDITIONS}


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


@st.cache_data(show_spinner=False)
def what_if(
    station: int,
    issued_at: pd.Timestamp,
    horizon: int,
    conditions: Mapping[str, float],
) -> pd.DataFrame:
    """Dự báo gốc và dự báo khi đổi ``conditions``, gọi thẳng các model đã lưu."""
    return journey(station, issued_at, horizon, conditions)["final"][WHAT_IF_COLUMNS]


@st.cache_data(show_spinner=False)
def journey(
    station: int, issued_at: pd.Timestamp, horizon: int, conditions: Mapping[str, float]
) -> dict[str, pd.DataFrame]:
    """Số liệu của sáu chặng trên trang Thử tay, theo thứ tự xử lý."""
    raw = raw_day(ROOT, station, issued_at)
    cleaned = cleaned_day(ROOT, station, issued_at)
    base, changed = feature_rows(ROOT, station, issued_at, conditions)
    base_scaled, changed_scaled = scaled_rows(ROOT, base, changed)
    guesses = model_guesses(ROOT, station, issued_at, horizon, base, changed, conditions)
    return {
        "raw": raw.assign(time=raw["time"].dt.tz_localize(None)),
        "cleaned": cleaned.assign(time=cleaned["time"].dt.tz_localize(None)),
        "base": base,
        "changed": changed,
        "base_scaled": base_scaled,
        "changed_scaled": changed_scaled,
        "guesses": guesses,
        "final": final_result(ROOT, station, issued_at, horizon, guesses),
    }


@st.cache_data(show_spinner=False)
def fault_example() -> tuple[int, pd.Timestamp] | None:
    """Tìm giờ Test có phép sửa cảm biến để mở đúng ví dụ trên trang."""
    example = find_fault_example(ROOT)
    if example is None:
        return None
    station, moment = example
    return station, pd.Timestamp(moment).tz_localize(None)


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
