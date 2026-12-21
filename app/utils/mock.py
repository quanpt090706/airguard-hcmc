"""Số liệu minh họa, cố định theo trạm. Không phải số đo hay kết quả thật."""

from __future__ import annotations

from collections.abc import Mapping
from statistics import NormalDist

import numpy as np
import pandas as pd
from airguard.config import (
    ALL_STATIONS,
    HORIZONS,
    INTERVAL_LEVEL,
    MODELS,
    MULTI_TASK,
    POLLUTANTS,
    STATIONS,
)

START, END = pd.Timestamp("2022-05-05 00:00"), pd.Timestamp("2022-05-19 23:00")

# (mức nền, biên độ ngày đêm, giờ cao nhất, nhiễu)
_SHAPE = {"pm25": (31, 8, 20, 2.2), "no2": (60, 14, 19, 4.0), "o3": (78, 24, 14, 5.0)}
_STATION_LEVEL = {1: 0.9, 2: 1.12, 3: 1.06, 4: 1.0, 5: 1.18, 6: 0.97}


def _round(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.round(dict.fromkeys(frame.select_dtypes("float").columns, 1))


def _clean(station: int) -> pd.DataFrame:
    """Chuỗi trước khi chèn số đo bất thường."""
    rng = np.random.default_rng(100 + station)
    time = pd.date_range(START, END, freq="h")
    hour, n = time.hour.to_numpy(), len(time)

    def wave(peak: float) -> np.ndarray:
        return np.cos((hour - peak) / 24 * 2 * np.pi)

    def drift(scale: float) -> np.ndarray:
        steps = rng.normal(0, 1, n)
        out = np.zeros(n)
        for i in range(1, n):
            out[i] = 0.94 * out[i - 1] + steps[i]
        return out / out.std() * scale

    rain = np.where((rng.random(n) < 0.16) & (hour >= 14) & (hour <= 20), rng.gamma(1.6, 3, n), 0)
    data = {
        "time": time,
        "temperature": 29 + 3.6 * wave(13) + drift(0.7),
        "humidity": np.clip(74 - 13 * wave(13) + drift(3) + (rain > 0) * 6, 35, 99),
        "wind_speed": np.clip(2.5 + 1.1 * wave(15) + drift(0.5), 0.2, None),
        "rain": rain,
    }
    for pollutant, (level, swing, peak, noise) in _SHAPE.items():
        values = level + swing * wave(peak) + drift(level * 0.12) + rng.normal(0, noise, n)
        data[pollutant] = np.clip(values * _STATION_LEVEL[station], 3, None)
    return _round(pd.DataFrame(data))


def observations(station: int) -> pd.DataFrame:
    frame = _clean(station).assign(anomaly="", anomaly_reason="")
    # Một đỉnh giả trong ngày 12/05, mỗi trạm một giờ khác nhau.
    spike = pd.Timestamp("2022-05-12 02:00") + pd.Timedelta(hours=(station - 4) % 6)
    row = frame["time"] == spike
    frame.loc[row, "pm25"] = 74.0 + station - 4
    frame.loc[row, "anomaly"] = "pm25"
    frame.loc[row, "anomaly_reason"] = "Tăng vọt trong 1 giờ rồi về lại"
    return frame


def forecasts(station: int) -> pd.DataFrame:
    rng = np.random.default_rng(200 + station)
    clean = _clean(station).set_index("time")
    last = max(HORIZONS)
    issued = clean.index[24:-last]
    # Nửa độ rộng khoảng 80% của phân phối chuẩn, tính theo độ lệch chuẩn.
    z = NormalDist().inv_cdf(0.5 + INTERVAL_LEVEL / 2)
    parts = []
    for pollutant in POLLUTANTS:
        series = clean[pollutant]
        current = series.reindex(issued).to_numpy()
        for horizon in HORIZONS:
            truth = series.reindex(issued + pd.Timedelta(hours=horizon)).to_numpy()
            # Sai số của model khoảng 60% sai số của "giữ số hiện tại".
            sd = 0.6 * np.std(truth - current)
            value = np.clip(truth + rng.normal(0, sd, len(issued)), 2, None)
            parts.append(
                pd.DataFrame(
                    {
                        "issued_at": issued,
                        "horizon": horizon,
                        "pollutant": pollutant,
                        "value": value,
                        "low": np.clip(value - z * sd, 0, None),
                        "high": value + z * sd,
                        "baseline": current,
                    }
                )
            )
    return _round(pd.concat(parts, ignore_index=True))


def what_if(
    station: int, issued_at: pd.Timestamp, horizon: int, conditions: Mapping[str, float]
) -> pd.DataFrame:
    # Mức đổi của từng chất khi mỗi điều kiện tăng 1 đơn vị.
    effect = {
        "pm25": {"pm25": 0.8, "wind_speed": -3.5, "rain": -0.6, "temperature": 0.2, "humidity": 0.08},
        "no2": {"pm25": 0.4, "wind_speed": -5.2, "rain": -0.5, "temperature": -0.3, "humidity": 0.05},
        "o3": {"pm25": -0.1, "wind_speed": 2.8, "rain": -0.9, "temperature": 2.1, "humidity": -0.3},
    }  # fmt: skip
    now = _clean(station).set_index("time").loc[issued_at]
    rows = forecasts(station)
    rows = rows[(rows["issued_at"] == issued_at) & (rows["horizon"] == horizon)]
    fade = {1: 1.0, 6: 0.6, 24: 0.25}[horizon]
    out = []
    for _, row in rows.iterrows():
        shift = sum(
            effect[row["pollutant"]][name] * (value - now[name]) * fade
            for name, value in conditions.items()
        )
        out.append((row["pollutant"], row["value"], round(max(row["value"] + shift, 0), 1)))
    return pd.DataFrame(out, columns=["pollutant", "base", "value"])


def metrics() -> pd.DataFrame:
    # RMSE của học riêng ở mốc 1 giờ và hệ số của các model còn lại so với nó.
    base = {"pm25": 6.0, "no2": 11.1, "o3": 14.0}
    ratio = {
        "tree_multi": 1.16, "svr": 1.04, "ridge": 1.07, "lasso": 1.08, "linear": 1.09,
        "same_hour": 1.42, "persistence": 1.24,
    }  # fmt: skip
    gain = {  # Học chung giảm sai số bao nhiêu so với học riêng
        1: {"pm25": 0.03, "no2": 0.01, "o3": -0.02},
        6: {"pm25": 0.06, "no2": 0.04, "o3": 0.02},
        24: {"pm25": 0.09, "no2": 0.07, "o3": 0.06},
    }
    growth = {1: 1.0, 6: 1.45, 24: 1.75}
    deviation = {"pm25": 14.2, "no2": 28.0, "o3": 37.5}
    cover = {"pm25": 0.81, "no2": 0.79, "o3": 0.77}  # Gần mức 80% đã đặt
    rows = []
    for station in (ALL_STATIONS, *STATIONS):
        level = _STATION_LEVEL.get(station, 1.0)
        for model in MODELS:
            for horizon in HORIZONS:
                for pollutant in POLLUTANTS:
                    if model == MULTI_TASK:
                        # Mức lợi thay đổi nhẹ giữa các trạm
                        factor = 1 - gain[horizon][pollutant] - (level - 1) * 0.1
                    else:
                        factor = ratio.get(model, 1.0)
                    if horizon == 24 and model in ("same_hour", "persistence"):
                        factor = 1.28  # Ở mốc 24 giờ hai mốc đối chiếu là một
                    rmse = base[pollutant] * growth[horizon] * level * factor
                    rows.append(
                        {
                            "station": station,
                            "model": model,
                            "horizon": horizon,
                            "pollutant": pollutant,
                            "mae": rmse * 0.74,
                            "rmse": rmse,
                            "r2": 1 - (rmse / deviation[pollutant]) ** 2,
                            "coverage": cover[pollutant] - (horizon == 24) * 0.02 - (level - 1) * 0.1
                            if model == MULTI_TASK
                            else np.nan,
                            "n": 1040 * (len(STATIONS) if station == ALL_STATIONS else 1),
                        }
                    )
    return pd.DataFrame(rows)
