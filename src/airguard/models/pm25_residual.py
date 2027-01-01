"""Train-only PM2.5 cycle and issue-time baselines for RF experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from airguard.config import HISTORY_HOURS, STATIONS
from airguard.data.load import validate_hourly
from airguard.features.build import FEATURE_COLUMNS

HISTORY_COLUMNS = [f"pm25_t_minus_{lag}h" for lag in range(HISTORY_HOURS)]
EXTRA_COLUMNS = [
    "pm_log_day_mean",
    "pm_log_recent_6h_mean",
    "pm_log_recent_3h_median",
    "pm_log_change_3h",
    "pm_log_change_6h",
    "pm_log_change_12h",
    "target_hour_sin",
    "target_hour_cos",
    "target_weekend",
]
COMPACT_COLUMNS = [
    "pm25",
    "no2",
    "o3",
    "temperature",
    "humidity",
    "wind_speed",
    "rain",
    *(
        f"{name}_mean_{hours}h"
        for hours in (3, 6, 24)
        for name in ("pm25", "no2", "o3")
    ),
    *(
        f"{name}_mean_{hours}h"
        for hours in (6, 24)
        for name in ("temperature", "humidity", "wind_speed", "rain")
    ),
    *EXTRA_COLUMNS,
    *(f"station_{station}" for station in STATIONS),
]


def history_for_samples(inputs: pd.DataFrame, samples: pd.DataFrame) -> np.ndarray:
    """Return current PM2.5 and the 23 cleaned observations known at issue time."""
    validate_hourly(inputs)
    history = inputs[["station", "time", "pm25", "previous_pm25"]].copy()
    history[HISTORY_COLUMNS[0]] = history.pm25
    previous = history.groupby("station", sort=False).previous_pm25
    for lag in range(1, HISTORY_HOURS):
        history[HISTORY_COLUMNS[lag]] = previous.shift(lag - 1)
    keys = samples[["station", "issued_at"]].copy()
    keys["_position"] = np.arange(len(keys))
    joined = keys.merge(
        history[["station", "time", *HISTORY_COLUMNS]],
        left_on=["station", "issued_at"],
        right_on=["station", "time"],
        how="left",
        validate="one_to_one",
        sort=False,
    ).sort_values("_position")
    values = joined[HISTORY_COLUMNS].to_numpy(dtype=float)
    if values.shape != (len(samples), HISTORY_HOURS) or not np.isfinite(values).all():
        raise ValueError("Mẫu phải có đủ 24 giờ lịch sử PM2.5 tại giờ phát")
    if (values < 0).any() or not np.allclose(values[:, 0], samples.pm25.to_numpy()):
        raise ValueError("Lịch sử PM2.5 không khớp số đo tại giờ phát")
    return values


def long_history_baseline(
    inputs: pd.DataFrame,
    samples: pd.DataFrame,
    horizon: int,
    fallback_log: np.ndarray,
    *,
    days: int = 28,
) -> np.ndarray:
    """Past same-hour PM2.5 profile, with a 24-hour fallback when history is sparse.

    Every lookup ends at the issue hour. No target, future observation, or
    held-out label contributes to this baseline.
    """
    if horizon not in (6, 24) or days < 1:
        raise ValueError("Mốc dự báo hoặc số ngày lịch sử không hợp lệ")
    fallback = np.asarray(fallback_log, dtype=float)
    if fallback.shape != (len(samples),) or not np.isfinite(fallback).all():
        raise ValueError("Nền dự phòng phải khớp mẫu và hữu hạn")
    validate_hourly(inputs)
    observed = inputs[["station", "time", "pm25", "previous_pm25"]].copy()
    result = fallback.copy()
    day_ns = pd.Timedelta(days=1).value
    for station, station_inputs in observed.groupby("station", sort=False):
        station_inputs = station_inputs.sort_values("time")
        times = pd.DatetimeIndex(station_inputs.time).as_unit("ns").asi8
        hours = station_inputs.time.dt.hour.to_numpy(dtype=int)
        # The next row's previous_pm25 is the causally cleaned value for each
        # past hour. The issue hour itself uses its current observed value.
        cleaned_past = station_inputs.previous_pm25.shift(-1).to_numpy(dtype=float)
        current = station_inputs.pm25.to_numpy(dtype=float)
        rows = np.flatnonzero(samples.station.to_numpy() == station)
        for row in rows:
            issued = pd.Timestamp(samples.issued_at.iloc[row])
            end = np.searchsorted(times, issued.value, side="right")
            start = np.searchsorted(times, issued.value - days * day_ns, side="left")
            target_hour = (issued.hour + horizon) % 24
            distance = np.abs(hours[start:end] - target_hour)
            distance = np.minimum(distance, 24 - distance)
            past = cleaned_past[start:end].copy()
            at_issue = times[start:end] == issued.value
            past[at_issue] = current[start:end][at_issue]
            valid = (distance <= 1) & np.isfinite(past) & (past >= 0)
            if not valid.any():
                continue
            ages = (issued.value - times[start:end][valid]) / day_ns
            hour_weight = np.where(distance[valid] == 0, 1.0, 0.5)
            weights = hour_weight * np.exp2(-ages / 14)
            past_level = np.average(np.log1p(past[valid]), weights=weights)
            # A few past observations should not overpower the 24-hour baseline.
            share = weights.sum() / (weights.sum() + 3.0)
            result[row] = share * past_level + (1.0 - share) * fallback[row]
    return result


def features(
    samples: pd.DataFrame, history: np.ndarray, horizon: int, *, full_63: bool = False
) -> pd.DataFrame:
    """Build the same issue-time X for single and multi-output forests."""
    if history.shape != (len(samples), HISTORY_HOURS):
        raise ValueError("Lịch sử và mẫu phải cùng số dòng")
    if full_63:
        return samples[FEATURE_COLUMNS].copy()
    log_history = np.log1p(history)
    target_time = samples.issued_at + pd.Timedelta(hours=horizon)
    phase = target_time.dt.hour.to_numpy() * (2 * np.pi / 24)
    engineered = pd.DataFrame(
        {
            "pm_log_day_mean": log_history.mean(axis=1),
            "pm_log_recent_6h_mean": log_history[:, :6].mean(axis=1),
            "pm_log_recent_3h_median": np.median(log_history[:, :3], axis=1),
            "pm_log_change_3h": log_history[:, :3].mean(axis=1)
            - log_history[:, 3:6].mean(axis=1),
            "pm_log_change_6h": log_history[:, :6].mean(axis=1)
            - log_history[:, 6:12].mean(axis=1),
            "pm_log_change_12h": log_history[:, :12].mean(axis=1)
            - log_history[:, 12:24].mean(axis=1),
            "target_hour_sin": np.sin(phase),
            "target_hour_cos": np.cos(phase),
            "target_weekend": target_time.dt.dayofweek.ge(5).astype(int).to_numpy(),
        },
        index=samples.index,
    )
    result = pd.concat([samples, engineered], axis=1)[COMPACT_COLUMNS]
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Đặc trưng thử nghiệm chứa giá trị thiếu")
    return result


@dataclass(frozen=True)
class PM25Baseline:
    """Diurnal profile and station typical level fitted on development Train only."""

    cycle: np.ndarray  # station index 0..6, hour 0..23, on log1p scale
    typical: np.ndarray  # station index 0..6, on log1p scale

    @classmethod
    def fit(
        cls, train: pd.DataFrame, history: np.ndarray, *, use_cycle: bool
    ) -> PM25Baseline:
        if train.empty or history.shape != (len(train), HISTORY_HOURS):
            raise ValueError("Cần lịch sử cho mọi mẫu Train")
        log_history = np.log1p(history)
        stations = train.station.to_numpy(dtype=int)
        hours = train.issued_at.dt.hour.to_numpy(dtype=int)
        deviation = log_history[:, 0] - log_history.mean(axis=1)
        cycle = np.zeros((max(STATIONS) + 1, 24), dtype=float)
        if use_cycle:
            global_sum = np.bincount(hours, weights=deviation, minlength=24)
            global_n = np.bincount(hours, minlength=24)
            global_curve = _smooth(global_sum, global_n)
            global_curve -= global_curve.mean()
            for station in STATIONS:
                selected = stations == station
                station_sum = np.bincount(
                    hours[selected], weights=deviation[selected], minlength=24
                )
                station_n = np.bincount(hours[selected], minlength=24)
                smoothed = _smooth(station_sum, station_n)
                smoothed_n = station_n + np.roll(station_n, 1) + np.roll(station_n, -1)
                weight = smoothed_n / (smoothed_n + 30)
                cycle[station] = weight * smoothed + (1 - weight) * global_curve
                cycle[station] -= cycle[station].mean()
        detrended_current = log_history[:, 0] - cycle[stations, hours]
        global_typical = float(np.median(detrended_current))
        typical = np.full(max(STATIONS) + 1, global_typical)
        for station in STATIONS:
            values = detrended_current[stations == station]
            if len(values):
                weight = len(values) / (len(values) + 30)
                typical[station] = (
                    weight * np.median(values) + (1 - weight) * global_typical
                )
        return cls(cycle, typical)

    def predict(
        self, samples: pd.DataFrame, history: np.ndarray, horizon: int
    ) -> np.ndarray:
        """Issue-time PM2.5 log baseline; never reads the future target."""
        if horizon not in (6, 24) or history.shape != (len(samples), HISTORY_HOURS):
            raise ValueError("Nền chỉ hỗ trợ +6h, +24h và lịch sử 24 giờ")
        station = samples.station.to_numpy(dtype=int)
        issue_hour = samples.issued_at.dt.hour.to_numpy(dtype=int)
        past_hours = (issue_hour[:, None] - np.arange(HISTORY_HOURS)[None, :]) % 24
        detrended = np.log1p(history) - self.cycle[station[:, None], past_hours]
        day = detrended.mean(axis=1)
        recent = (
            detrended[:, :6].mean(axis=1) + np.median(detrended[:, :3], axis=1)
        ) / 2
        level = (
            0.65 * day + 0.35 * recent
            if horizon == 6
            else (0.30 * self.typical[station] + 0.35 * day + 0.35 * recent)
        )
        return level + self.cycle[station, (issue_hour + horizon) % 24]


@dataclass
class PM25ResidualForest:
    """Train-fitted forest for the selected PM2.5 horizon only."""

    model: RandomForestRegressor
    scaler: StandardScaler
    baseline: PM25Baseline
    horizon: int
    variant: str
    kind: str

    def predict(self, samples: pd.DataFrame, history: np.ndarray) -> np.ndarray:
        X = features(
            samples, history, self.horizon, full_63=self.variant.endswith("_63")
        )
        baseline_log = (
            self.baseline.predict(samples, history, self.horizon)
            if self.variant != "log"
            else None
        )
        scaled = np.asarray(self.model.predict(X))
        if self.kind == "rf_multi":
            return inverse_targets(scaled, self.scaler, baseline_log)
        if self.kind == "rf_single":
            pm_log = scaled.reshape(-1) * self.scaler.scale_[0] + self.scaler.mean_[0]
            if baseline_log is not None:
                pm_log += baseline_log
            return np.maximum(0, np.expm1(pm_log)).reshape(-1, 1)
        raise ValueError("Loại rừng không hợp lệ")


@dataclass(frozen=True)
class PM25FinalPredictor:
    """Expose only PM2.5; NO2/O3 are auxiliary training targets."""

    forest: PM25ResidualForest
    interval_width: float

    def predict(self, samples: pd.DataFrame, history: np.ndarray) -> np.ndarray:
        return self.forest.predict(samples, history)[:, 0]

    def predict_interval(
        self, samples: pd.DataFrame, history: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        point = self.predict(samples, history)
        return np.maximum(0, point - self.interval_width), point + self.interval_width


def _smooth(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Circular three-hour mean, including the 23:00/00:00 boundary."""
    smooth_sum = total + np.roll(total, 1) + np.roll(total, -1)
    smooth_n = count + np.roll(count, 1) + np.roll(count, -1)
    return np.divide(smooth_sum, smooth_n, out=np.zeros(24), where=smooth_n > 0)


def training_targets(
    train: pd.DataFrame, horizon: int, baseline_log: np.ndarray | None
) -> tuple[pd.DataFrame, StandardScaler]:
    """Scale all three log targets using the current fitting window only."""
    pm = np.log1p(train[f"y_pm25_{horizon}h"].to_numpy())
    if baseline_log is not None:
        pm = pm - baseline_log
    raw = pd.DataFrame(
        {
            "pm25": pm,
            "no2": np.log1p(train[f"y_no2_{horizon}h"].to_numpy()),
            "o3": np.log1p(train[f"y_o3_{horizon}h"].to_numpy()),
        },
        index=train.index,
    )
    scaler = StandardScaler().fit(raw)
    return pd.DataFrame(
        scaler.transform(raw), index=train.index, columns=raw.columns
    ), scaler


def inverse_targets(
    predicted: np.ndarray, scaler: StandardScaler, baseline_log: np.ndarray | None
) -> np.ndarray:
    """Undo Train scaling and log1p before computing concentration metrics."""
    log_values = scaler.inverse_transform(np.asarray(predicted).reshape(-1, 3))
    if baseline_log is not None:
        log_values[:, 0] += baseline_log
    return np.maximum(0, np.expm1(log_values))
