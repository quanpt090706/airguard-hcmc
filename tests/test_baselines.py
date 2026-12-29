"""Hai mốc đối chiếu dùng số đo thật theo giờ địa phương."""

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, POLLUTANTS
from airguard.data.anomalies import flag_sensor_faults
from airguard.data.load import TIMEZONE
from airguard.models.baselines import persistence_forecast, same_hour_forecast

KEYS = ["station", "issued_at", "horizon", "pollutant"]


def observations():
    hours = pd.date_range("2021-06-08", periods=72, freq="h", tz=TIMEZONE)
    frame = pd.DataFrame({"station": 1, "time": hours})
    for offset, p in enumerate(POLLUTANTS):
        frame[p] = np.arange(len(hours), dtype=float) + 100 * offset
    return frame


def forecast_at(table, issued_at, pollutant="pm25"):
    rows = table.loc[table.issued_at.eq(issued_at) & table.pollutant.eq(pollutant)]
    return rows.set_index("horizon").sort_index().y_pred


def test_plan_example_and_shared_keys():
    obs = observations()
    now = obs.time.iloc[56]  # 08h ngày 10/06
    current = persistence_forecast(obs, HORIZONS)
    same = same_hour_forecast(obs, HORIZONS)
    pd.testing.assert_frame_equal(current[KEYS], same[KEYS])
    assert len(same) == 9 * len(obs) and not same.duplicated(KEYS).any()
    assert current.model.eq("persistence").all() and same.model.eq("same_hour").all()
    for offset, p in enumerate(POLLUTANTS):
        assert forecast_at(current, now, p).tolist() == [56 + 100 * offset] * 3
        assert forecast_at(same, now, p).tolist() == [i + 100 * offset for i in (33, 38, 56)]
    pd.testing.assert_frame_equal(current.loc[current.horizon.eq(24), KEYS + ["y_pred"]],
                                  same.loc[same.horizon.eq(24), KEYS + ["y_pred"]])


def test_cross_midnight_and_insufficient_history():
    obs = observations()
    same = same_hour_forecast(obs, HORIZONS)
    assert forecast_at(same, obs.time.iloc[47]).tolist() == [24, 29, 47]
    first = forecast_at(same, obs.time.iloc[0])
    assert first.loc[[1, 6]].isna().all() and first.loc[24] == 0


def test_missing_or_faulty_history_falls_back_by_day_and_pollutant():
    obs = observations()
    obs.loc[33, "no2"] = np.nan
    obs["anomaly"] = ""
    obs.loc[33, "anomaly"] = "pm25"
    now = obs.time.iloc[56]
    same = same_hour_forecast(obs.drop(index=38), HORIZONS)
    assert forecast_at(same, now).tolist() == [9, 14, 56]
    assert forecast_at(same, now, "no2").loc[1] == 109
    assert forecast_at(same, now, "o3").loc[1] == 233


def test_missing_current_and_separate_stations():
    obs = observations()
    now = obs.time.iloc[56]
    obs.loc[56, "pm25"] = np.nan
    second = obs.iloc[48:].assign(station=2, pm25=777.0)
    mixed = pd.concat([second, obs]).sample(frac=1, random_state=1)
    same = same_hour_forecast(mixed, HORIZONS)
    assert forecast_at(same[same.station == 1], now).loc[24] == 32
    assert pd.isna(forecast_at(same[same.station == 2], now).loc[1])
    assert forecast_at(persistence_forecast(obs, HORIZONS), now).isna().all()


def test_future_cannot_mask_current_value():
    raw = observations()
    raw.loc[56, "pm25"] = 300
    later = raw.copy()
    later.loc[57:, list(POLLUTANTS)] = 999.0
    limits = {p: (50.0, 5.0) for p in POLLUTANTS}
    a, b = (flag_sensor_faults(df, limits) for df in (raw, later))
    assert a.fault_pm25.iloc[56] and not b.fault_pm25.iloc[56]
    for fn in (persistence_forecast, same_hour_forecast):
        left, right = fn(a, HORIZONS), fn(b, HORIZONS)
        now = raw.time.iloc[56]
        pd.testing.assert_frame_equal(left[left.issued_at <= now], right[right.issued_at <= now])
        assert forecast_at(left, now).loc[24] == 300


@pytest.mark.parametrize("horizons", [(), (0,), (6, 6), (25,)])
def test_invalid_horizons(horizons):
    for fn in (persistence_forecast, same_hour_forecast):
        with pytest.raises(ValueError):
            fn(observations(), horizons)


def test_run_keeps_missing_forecasts_and_separate_fault_masks(tmp_path):
    from airguard.models.baselines import run

    directory = tmp_path / "data" / "processed"
    directory.mkdir(parents=True)
    raw = observations()
    raw.to_parquet(directory / "observations.parquet", index=False)
    masks = raw[["station", "time"]].copy()
    for p in POLLUTANTS:
        masks[f"fault_{p}"] = False
    masks.loc[33, ["fault_pm25", "fault_o3"]] = True
    masks.iloc[::-1].to_parquet(directory / "labels.parquet", index=False)
    run(tmp_path)
    result = pd.read_parquet(directory / "baselines.parquet")
    assert len(result) == len(raw) * 18
    assert not result.duplicated([*KEYS, "model"]).any()
    same = result[result.model.eq("same_hour")]
    for p in ("pm25", "o3"):
        row = same[(same.issued_at == raw.time.iloc[56]) & (same.horizon == 1) & (same.pollutant == p)]
        assert row.source_time.item() == raw.time.iloc[9]
    assert same.y_pred.isna().equals(same.source_time.isna())
    coverage = pd.read_csv(tmp_path / "reports" / "baseline_coverage.csv")
    assert coverage.both_complete.item() == 49
