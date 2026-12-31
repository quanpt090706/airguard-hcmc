"""Các trường hợp dễ nhầm lỗi cảm biến với đỉnh ô nhiễm hoặc rò rỉ thời gian."""

import pandas as pd
import pytest

from airguard.config import PERIODS, POLLUTANTS
from airguard.data.anomalies import (
    fit_thresholds,
    flag_sensor_faults,
    mask_faulty,
    observations_as_of,
)
from airguard.data.clean import fill_inputs, model_tables
from airguard.data.load import TIMEZONE

LIMITS = {p: (40.0, 5.0) for p in POLLUTANTS}


def series(values, start="2021-04-01", station=1):
    return pd.DataFrame({
        "time": pd.date_range(start, periods=len(values), freq="h", tz=TIMEZONE),
        "station": station, "pm25": values, "no2": 4.0, "o3": 5.0,
        "temperature": 27.0, "humidity": 70.0, "wind_speed": 3.0, "rain": 0.0,
    })


@pytest.mark.parametrize("last,expected", [(11, "pm25"), (102, ""), (None, "")])
def test_need_next_reading(last, expected):
    raw = series([10, 100, last])
    flags = flag_sensor_faults(raw, LIMITS)
    assert flags.anomaly.tolist() == ["", expected, ""]
    assert bool(flags.anomaly_reason.iloc[1]) == bool(expected)
    view = observations_as_of(flags, raw.time.iloc[1])
    assert view.anomaly.iloc[-1] == "pm25"
    assert "kiểm tra" in view.anomaly_reason.iloc[-1]
    assert view.time.max() == raw.time.iloc[1]
    assert flags.pm25.iloc[1] == 100


def test_multiple_pollutants_mask_only_affected_cells():
    raw = series([10, 100, 11])
    raw["o3"] = [5, 60, 4]
    flags = flag_sensor_faults(raw, LIMITS)
    assert flags.anomaly.iloc[1] == "pm25"
    assert flags.fault_pm25.iloc[1] and flags.fault_o3.iloc[1]
    masked = mask_faulty(flags)
    assert masked.loc[1, ["pm25", "o3"]].isna().all()
    assert masked.no2.iloc[1] == 4
    pd.testing.assert_frame_equal(flags[raw.columns], raw)


@pytest.mark.parametrize("boundary", PERIODS[1:])
def test_next_split_cannot_confirm_fault(boundary):
    start = pd.Timestamp(boundary) - pd.Timedelta(hours=2)
    flags = flag_sensor_faults(series([10, 100, 11], start), LIMITS)
    assert not flags.fault_pm25.any()


def test_forward_only_and_no_label_fill():
    a = series([0, None, None, 12])
    b = series([None, 5, 6, 7], station=2)
    frame = pd.concat([a, b], ignore_index=True)
    frame["y_pm25_1h"] = frame.pm25
    filled = fill_inputs(frame)
    assert filled.pm25.iloc[1] == 0
    assert pd.isna(filled.pm25.iloc[2]) and pd.isna(filled.pm25.iloc[4])
    pd.testing.assert_series_equal(filled.y_pm25_1h, frame.y_pm25_1h)
    with pytest.raises(ValueError):
        fill_inputs(frame.drop(index=1))


def test_no_cross_station_spike():
    rows = pd.concat([series([10, 100]), series([11], station=2)], ignore_index=True)
    assert not flag_sensor_faults(rows, LIMITS).fault_pm25.any()


def test_only_train_determines_thresholds():
    start = pd.Timestamp(PERIODS[1], tz=TIMEZONE) - pd.Timedelta(hours=6)
    raw = series([5, 8, 6, 7, 9, 13, 14, 500], start)
    assert fit_thresholds(raw) == fit_thresholds(raw.iloc[:6])


def test_future_cannot_rewrite_current_inputs_or_warning():
    raw = series([10] * 23 + [100, 11, 12])
    changed = raw.copy()
    changed.loc[24:, list(POLLUTANTS)] = 999
    a, b = (flag_sensor_faults(df, LIMITS) for df in (raw, changed))
    x, y = model_tables(a)
    other, _ = model_tables(b)
    pd.testing.assert_frame_equal(x.iloc[:24], other.iloc[:24])
    pd.testing.assert_frame_equal(observations_as_of(a, raw.time.iloc[23]),
                                  observations_as_of(b, raw.time.iloc[23]))
    assert x.ready.iloc[23] and x.pm25.iloc[23] == 100
    assert pd.isna(y.pm25.iloc[23])
    assert x.previous_pm25.iloc[24] == 10
    assert other.previous_pm25.iloc[24] == 100


def test_long_gap_blocks_history_and_labels_remain_missing():
    raw = series([9] * 24 + [None, None] + [8] * 24)
    inputs, labels = model_tables(flag_sensor_faults(raw, LIMITS))
    assert inputs.ready.iloc[23] and not inputs.ready.iloc[24:49].any()
    assert inputs.ready.iloc[49]
    assert labels.pm25.iloc[24:26].isna().all()


def test_export_and_time_specific_alerts(tmp_path):
    from utils.data import OBSERVATION_COLUMNS

    from airguard.data.quality import run

    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    raw = series([10] * 240 + [100, 100, 10], "2021-04-21")
    raw.to_parquet(processed / "hourly_weather.parquet", index=False)
    run(tmp_path)
    obs = pd.read_parquet(processed / "observations.parquet")
    assert list(obs) == ["station", *OBSERVATION_COLUMNS]
    pd.testing.assert_frame_equal(obs[raw.columns], raw)
    assert obs.anomaly.eq("").all()
    pending = observations_as_of(obs, raw.time.iloc[240], fit_thresholds(raw))
    assert pending.anomaly.iloc[-1] == "pm25"
    assert pending.time.max() == raw.time.iloc[240]
    assert pd.read_parquet(processed / "inputs.parquet").ready.sum() == len(raw) - 23
    labels = pd.read_parquet(processed / "labels.parquet")
    assert labels.pm25.eq(raw.pm25).all()
