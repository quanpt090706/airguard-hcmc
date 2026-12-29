"""Cảnh báo ngay khi tăng vọt, chỉ xác nhận nghi lỗi sau khi có giờ kế tiếp."""

from __future__ import annotations

import pandas as pd

from airguard.config import PERIODS, POLLUTANTS
from airguard.data.load import TIMEZONE, validate_hourly

JUMP_QUANTILE = 0.995
RETURN_QUANTILE = 0.75
Thresholds = dict[str, tuple[float, float]]


def fit_thresholds(df: pd.DataFrame, jump_quantile: float = JUMP_QUANTILE) -> Thresholds:
    """Ước lượng độ tăng và dung sai quay về từ biến động tuyệt đối trên Train."""
    validate_hourly(df)
    train = df.loc[df.time.ge(PERIODS[0]) & df.time.lt(PERIODS[1])]
    changes = train.groupby("station")[list(POLLUTANTS)].diff().abs()
    if changes.count().eq(0).any():
        raise ValueError("Thiếu cặp số đo liên tiếp trên Train để tính ngưỡng")
    return {p: (float(changes[p].quantile(jump_quantile)),
                float(changes[p].quantile(RETURN_QUANTILE))) for p in POLLUTANTS}


def flag_sensor_faults(df: pd.DataFrame, thresholds: Thresholds | None = None) -> pd.DataFrame:
    """Giữ giá trị gốc. Cờ fault là kết luận hồi cứu, chỉ có từ giờ tiếp theo."""
    validate_hourly(df)
    if thresholds is None:
        thresholds = fit_thresholds(df)
    result = df.copy()
    # Ngăn xác nhận bằng dữ liệu của tập sau, kể cả sau ngày cuối Test.
    period = pd.DatetimeIndex(PERIODS, tz=TIMEZONE).searchsorted(df.time, side="right")
    station = df.groupby("station")
    within_period = df.groupby(["station", period])
    result["anomaly"] = ""
    result["anomaly_reason"] = ""
    for p in POLLUTANTS:
        jump, tolerance = thresholds[p]
        before = station[p].shift()
        after = within_period[p].shift(-1)
        candidate = (df[p] - before > jump).fillna(False)
        fault = candidate & (after - before).abs().le(tolerance).fillna(False)
        result[f"candidate_{p}"] = candidate
        result[f"fault_{p}"] = fault
        # Giao diện nhận một khóa. Bảng nhãn vẫn dùng toàn bộ cờ độc lập.
        show = fault & result.anomaly.eq("")
        result.loc[show, "anomaly"] = p
        result.loc[show, "anomaly_reason"] = "Tăng vọt trong 1 giờ rồi về gần mức trước đó"
    return result


def mask_faulty(df: pd.DataFrame) -> pd.DataFrame:
    """Che từng ô nghi lỗi trên bản sao dùng làm nhãn và lịch sử đã xác nhận."""
    result = df.copy()
    for p in POLLUTANTS:
        fault = df[f"fault_{p}"] if f"fault_{p}" in df else df.anomaly.eq(p)
        result.loc[fault, p] = float("nan")
    return result


def observations_as_of(
    flagged: pd.DataFrame, now: pd.Timestamp, thresholds: Thresholds | None = None
) -> pd.DataFrame:
    """Với observations.parquet, truyền thêm ngưỡng đã học trên Train."""
    view = flagged.loc[flagged.time <= now].copy()
    current = view.time.eq(now)
    view.loc[current, ["anomaly", "anomaly_reason"]] = ""
    for p in POLLUTANTS:
        if f"candidate_{p}" in view:
            candidate = view[f"candidate_{p}"]
        elif thresholds is not None:
            candidate = view.groupby("station")[p].diff().gt(thresholds[p][0])
        else:
            raise ValueError("Cần ngưỡng Train khi đọc observations.parquet")
        pending = current & candidate & view.anomaly.eq("")
        view.loc[pending, "anomaly"] = p
        view.loc[pending, "anomaly_reason"] = "Cần kiểm tra khi có số đo giờ sau"
    internal = [f"{kind}_{p}" for kind in ("fault", "candidate") for p in POLLUTANTS]
    return view.drop(columns=internal, errors="ignore")
