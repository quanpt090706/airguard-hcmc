"""Làm sạch và đưa số đo về lưới giờ. Phụ trách: thành viên 1."""

from __future__ import annotations

import pandas as pd

from airguard.config import HISTORY_HOURS, POLLUTANTS
from airguard.data.anomalies import mask_faulty
from airguard.data.load import KEYS, validate_hourly, validate_keys
from airguard.data.weather import FIELDS

INPUTS = [*POLLUTANTS, *FIELDS.values()]
FILL_LIMIT = 1


def to_hourly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Đưa số đo của từng trạm về lưới theo giờ liên tục.

    Vào: bảng đã load. Ra: mỗi trạm có đủ mọi giờ, giờ thiếu là dòng NaN.
    """
    validate_keys(df)
    if df.empty:
        return df.copy()
    grids = []
    for station, rows in df.groupby("station", sort=True):
        hourly = rows.set_index("time").asfreq("h")
        hourly["station"] = station
        grids.append(hourly.reset_index())
    return pd.concat(grids, ignore_index=True)[df.columns]


def fill_inputs(df: pd.DataFrame, limit: int = FILL_LIMIT) -> pd.DataFrame:
    """Chỉ điền các cột đầu vào, không lan sang trạm khác hoặc điền nhãn."""
    validate_hourly(df)
    result = df.copy()
    columns = [key for key in INPUTS if key in df]
    if limit:
        result[columns] = df.groupby("station")[columns].ffill(limit=limit)
    return result


def model_tables(flagged: pd.DataFrame, limit: int = FILL_LIMIT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách đầu vào biết tại t và nhãn chưa điền. Cờ ở t chỉ tác động từ t+1."""
    labels = mask_faulty(flagged)
    observed = flagged[KEYS + INPUTS]
    inputs = fill_inputs(observed, limit)
    # Tại t đã biết kết quả kiểm tra t-1. Không dùng cờ hồi cứu của chính t.
    history = fill_inputs(labels[KEYS + INPUTS], limit)
    previous = history.groupby("station")[INPUTS].shift()
    inputs = inputs.join(previous.add_prefix("previous_"))
    # Cần 23 giờ trước đủ dữ liệu sau điền và ba số đo thực tại t cho Persistence.
    valid = previous.notna().all(axis=1)
    complete = valid.groupby(inputs.station).transform(
        lambda s: s.rolling(HISTORY_HOURS - 1).min().eq(1)
    )
    inputs["ready"] = (complete & observed[list(POLLUTANTS)].notna().all(axis=1)
                       & inputs[INPUTS].notna().all(axis=1))
    masks = [f"fault_{p}" for p in POLLUTANTS]
    return inputs, labels[KEYS + list(POLLUTANTS) + masks]
