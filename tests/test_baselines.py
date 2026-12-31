"""Kiểm tra Persistence, Same-hour và hồi quy tuyến tính đa đầu ra."""

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, PERIODS, POLLUTANTS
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


def test_linear_regression_three_targets_original_units():
    from airguard.features.split import fit_scaler
    from airguard.models.baselines import fit_linear_regression

    X = pd.DataFrame({"x": [1., 0., 2., 4., 3.], "z": [1., 3., 0., 2., 4.]})
    Y = pd.DataFrame({"pm25": 2 * X.x + 1, "no2": 50 - 3 * X.z, "o3": X.x + X.z + 10})
    sx, sy = fit_scaler(X), fit_scaler(Y)
    model = fit_linear_regression(sx.transform(X), sy.transform(Y))
    new = pd.DataFrame({"x": [2., 5.], "z": [1., 3.]})
    forecast = sy.inverse_transform(model.predict(sx.transform(new)))
    assert forecast.shape == (2, 3)
    np.testing.assert_allclose(forecast, [[5, 47, 13], [11, 41, 18]], atol=1e-10)
    with pytest.raises(ValueError):
        fit_linear_regression(X, Y.iloc[::-1])
    with pytest.raises(ValueError):
        fit_linear_regression(X, Y.assign(o3=np.nan))


def test_export_frozen_models_and_validation_only_by_default(tmp_path, monkeypatch):
    from airguard.config import STATIONS
    from airguard.features import split
    from airguard.features.build import FEATURE_COLUMNS, target_columns
    from airguard.models import linear_baseline
    from utils import data as dashboard

    directory = tmp_path / "data" / "processed"
    directory.mkdir(parents=True)
    times = pd.DatetimeIndex(PERIODS[:3], tz=TIMEZONE) + pd.Timedelta(days=2)
    features = pd.MultiIndex.from_product(
        [STATIONS, times], names=["station", "issued_at"]
    ).to_frame(index=False)
    for name in FEATURE_COLUMNS:
        features[name] = features.station.astype(float)
    features["ready"] = True
    for h in HORIZONS:
        for p, col in zip(POLLUTANTS, target_columns((h,))):
            features[col] = 2 * features[p] + h
    forecasts = features[["station", "issued_at"]].merge(
        pd.MultiIndex.from_product([HORIZONS, POLLUTANTS, ["persistence", "same_hour"]],
                                   names=KEYS[2:] + ["model"]).to_frame(index=False),
        how="cross",
    )
    forecasts["y_pred"] = forecasts.station.astype(float)
    features.to_parquet(directory / "features.parquet", index=False)
    forecasts.sample(frac=1, random_state=7).to_parquet(directory / "baselines.parquet", index=False)
    split.run(tmp_path)
    with pytest.raises(FileNotFoundError):
        linear_baseline.run(tmp_path, test=True)
    linear_baseline.run(tmp_path)
    assert not (directory / "quan_test.parquet").exists()
    artifact = tmp_path / "models" / "linear.json"
    frozen = artifact.read_bytes()
    monkeypatch.setattr(linear_baseline, "fit_linear_regression",
                        lambda *_: pytest.fail("Không fit lại khi xuất Test"))
    linear_baseline.run(tmp_path, test=True)
    assert artifact.read_bytes() == frozen
    shared = pd.read_parquet(directory / "linear_predictions.parquet")
    assert set(shared.split) == {"validation", "test"}
    assert shared.model.eq("linear").all() and shared.y_pred.ge(0).all()
    assert not shared.duplicated(KEYS + ["split"]).any()
    for name, hour in zip(["validation", "test"], times[1:]):
        result = pd.read_parquet(directory / f"quan_{name}.parquet")
        assert list(result) == [*KEYS, "model", "y_true", "y_pred"]
        assert result.issued_at.eq(hour).all()
        assert result.groupby(["station", "model"]).size().eq(9).all()
        assert set(result.model) == {"persistence", "same_hour", "linear"}
        linear = result.loc[result.model.eq("linear")]
        np.testing.assert_allclose(linear.y_pred, linear.y_true, atol=1e-10)
        assert result.groupby(KEYS).y_true.nunique().eq(1).all()
        assert result.y_pred.notna().all()
        assert not result.duplicated(KEYS + ["model"]).any()
    # Chỉ kiểm tra hợp đồng cột của giao diện, không thay thế dữ liệu mock.
    baseline = result.loc[result.model.eq("persistence"), KEYS + ["y_pred"]].rename(
        columns={"y_pred": "baseline"}
    )
    assert "baseline" in dashboard.FORECAST_COLUMNS
    assert baseline.baseline.eq(baseline.station).all()
    monkeypatch.setattr(dashboard, "forecasts", lambda station: baseline[baseline.station == station])
    projection = dashboard.forecast_at(4, times[-1])
    assert len(projection) == 9 and projection.baseline.eq(4.0).all()


def test_incomplete_forecasts_are_rejected():
    from airguard.features.build import target_columns
    from airguard.models.linear_baseline import handoff_table

    sample = pd.DataFrame({"station": [1], "issued_at": [pd.Timestamp(PERIODS[1], tz=TIMEZONE)],
                           "split": ["validation"], **{c: [1.] for c in target_columns()}})
    sample[list(POLLUTANTS)] = 1.
    forecasts = pd.DataFrame(columns=KEYS + ["model", "y_pred"])
    forecasts["issued_at"] = sample.issued_at.iloc[:0]
    with pytest.raises(ValueError):
        handoff_table(sample, sample[target_columns()], forecasts)


def test_future_observations_do_not_change_fixed_linear_forecast():
    from airguard.data.clean import INPUTS
    from airguard.features.build import FEATURE_COLUMNS, build_features, target_columns
    from airguard.features.split import fit_scaler
    from airguard.models.baselines import fit_linear_regression

    raw = observations().assign(temperature=25.0, humidity=70.0, rain=0.0, wind_speed=2.0)
    raw.loc[56, "pm25"] = 300.0
    limits = {p: (50.0, 5.0) for p in POLLUTANTS}
    first = build_features(flag_sensor_faults(raw, limits), HORIZONS)
    altered = raw.copy()
    altered.loc[57:, INPUTS] = 9999.0
    second = build_features(flag_sensor_faults(altered, limits), HORIZONS)
    # Nhãn xa nhất ở dòng 55, trước giờ dự báo tại dòng 56.
    train = first.iloc[23:32]
    sx = fit_scaler(train[FEATURE_COLUMNS])
    for h in HORIZONS:
        y = train[target_columns((h,))]
        sy = fit_scaler(y)
        model = fit_linear_regression(sx.transform(train[FEATURE_COLUMNS]), sy.transform(y))
        predictions = [
            sy.inverse_transform(model.predict(sx.transform(frame.loc[[56], FEATURE_COLUMNS])))
            for frame in (first, second)
        ]
        np.testing.assert_array_equal(*predictions)
