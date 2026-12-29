"""Đọc số đo HealthyAir, giữ nguyên giá trị thiếu và số 0."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airguard.config import STATIONS

TIMEZONE = "Asia/Ho_Chi_Minh"
KEYS = ["station", "time"]
COLUMNS = {"Station_No": "station", "date": "time", "PM2.5": "pm25", "NO2": "no2", "O3": "o3"}


def validate_keys(df: pd.DataFrame) -> None:
    """Mỗi khóa đại diện cho một trạm tại đúng đầu giờ địa phương."""
    if not df.station.isin(STATIONS).all():
        raise ValueError("Mã trạm bị thiếu hoặc không thuộc STATIONS")
    if df.time.isna().any() or str(df.time.dt.tz) != TIMEZONE:
        raise ValueError(f"Thời gian phải đầy đủ và thuộc múi giờ {TIMEZONE}")
    if not df.time.eq(df.time.dt.floor("h")).all():
        raise ValueError("Thời gian phải nằm đúng đầu giờ")
    if df.duplicated(KEYS).any():
        raise ValueError("Trùng khóa trạm và giờ")


def load_healthyair(path: Path) -> pd.DataFrame:
    """Đọc năm cột cần cho dự báo, tránh đảo ngày và tháng trong CSV."""
    df = pd.read_csv(path, usecols=list(COLUMNS), dtype={
        "Station_No": "int64", "PM2.5": "float64", "NO2": "float64", "O3": "float64",
    })
    df = df[list(COLUMNS)].rename(columns=COLUMNS)
    df["time"] = pd.to_datetime(df.time, format="%d-%m-%Y %H:%M").dt.tz_localize(TIMEZONE)
    validate_keys(df)
    return df.sort_values(KEYS, ignore_index=True)


def validate_hourly(df: pd.DataFrame) -> None:
    """Các bước dịch theo số dòng chỉ an toàn trên lưới giờ tăng liên tục."""
    validate_keys(df)
    step = df.groupby("station").time.diff().dropna()
    if not step.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Cần lưới giờ liên tục, tăng dần trong từng trạm")
