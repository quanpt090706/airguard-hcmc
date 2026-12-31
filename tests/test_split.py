"""Kiểm tra ranh giới thời gian, khóa mẫu chung và chuẩn hóa chỉ bằng Train."""

import json

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, PERIODS, POLLUTANTS, STATIONS
from airguard.data.load import TIMEZONE
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.features.split import fit_scaler, time_split

START, VAL, TEST, END = pd.DatetimeIndex(PERIODS, tz=TIMEZONE)


def test_label_touching_next_period_is_excluded():
    times = [cut - pd.Timedelta(hours=h) for cut in (VAL, TEST, END) for h in (25, 24, 0)]
    data = pd.DataFrame({"station": 1, "issued_at": times}).sample(frac=1, random_state=5)
    train, val, test = time_split(data, VAL, TEST, test_end=END)
    assert train.issued_at.tolist() == [times[0]]
    assert val.issued_at.tolist() == [VAL, times[3]]
    assert test.issued_at.tolist() == [TEST, times[6]]
    with pytest.raises(ValueError):
        time_split(data, TEST, VAL)
    with pytest.raises(ValueError):
        time_split(pd.concat([data, data]), VAL, TEST)


def test_scaler_roundtrip_and_column_order():
    y = pd.DataFrame({"pm25": [0., 1., 2.], "no2": [100., 200., 300.], "o3": [5.] * 3})
    scaler = fit_scaler(y)
    z = scaler.transform(y)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_transform(z), y, atol=1e-12)
    with pytest.raises(ValueError):
        scaler.transform(y[["no2", "o3", "pm25"]])


def fixtures():
    times = [START + pd.Timedelta(days=1), VAL, TEST]
    keys = pd.MultiIndex.from_product([STATIONS, times], names=["station", "issued_at"])
    features = keys.to_frame(index=False)
    for i, name in enumerate(FEATURE_COLUMNS + target_columns()):
        features[name] = np.arange(len(features), dtype=float) + i
    features["ready"] = True
    predictions = features[["station", "issued_at"]].merge(
        pd.MultiIndex.from_product(
            [HORIZONS, POLLUTANTS, ["persistence", "same_hour"]],
            names=["horizon", "pollutant", "model"],
        ).to_frame(index=False), how="cross"
    )
    predictions["y_pred"] = 10.0
    return features, predictions


def test_only_complete_keys_and_exclusive_loss_counts():
    from airguard.features.split import select_samples

    features, baselines = fixtures()
    features.loc[0, "ready"] = False
    features.loc[[0, 3], "y_no2_6h"] = np.nan
    features.loc[6, "rain_mean_6h"] = np.nan
    baselines.loc[9 * 18, "y_pred"] = np.nan
    baselines = baselines.drop(index=12 * 18 + 1)
    samples, audit = select_samples(features, baselines)
    assert samples[samples.split == "train"].station.tolist() == [6]
    assert len(samples) == 13
    totals = audit[audit.split == "train"].sum(numeric_only=True)
    assert totals.missing_inputs == 2 and totals.missing_targets == 1
    assert totals.missing_persistence == 1 and totals.missing_same_hour == 1
    assert totals.kept == 1
    with pytest.raises(ValueError):
        select_samples(features, pd.concat([baselines, baselines.iloc[[0]]]))


def test_split_audit_can_try_dates_without_changing_default():
    from airguard.features.split import select_samples

    features, baselines = fixtures()
    alternate = (PERIODS[0], "2021-05-10", PERIODS[2], PERIODS[3])
    selected, _ = select_samples(features, baselines, periods=alternate)
    assert selected.split.value_counts().to_dict() == {"train": 12, "test": 6}
    official, _ = select_samples(features, baselines)
    assert official.split.value_counts().to_dict() == {
        "train": 6, "validation": 6, "test": 6,
    }


def test_export_reuse_and_truth_join(tmp_path):
    from airguard.features.split import load_dataset, run, truth_table

    features, baselines = fixtures()
    directory = tmp_path / "data" / "processed"
    directory.mkdir(parents=True)
    baselines.to_parquet(directory / "baselines.parquet", index=False)
    for change in (0, 10000):
        features.loc[features.issued_at >= VAL, FEATURE_COLUMNS + target_columns()] += change
        features.to_parquet(directory / "features.parquet", index=False)
        run(tmp_path)
        metadata = json.loads((directory / "metadata.json").read_text())
        if not change:
            original = metadata["scalers"]
        else:
            assert metadata["scalers"] == original

    samples, sx, sy = load_dataset(directory)
    assert len(samples) == 18 and set(samples.split) == {"train", "validation", "test"}
    assert set(sy) == set(HORIZONS)
    for h in HORIZONS:
        y = samples[target_columns((h,))]
        np.testing.assert_allclose(sy[h].inverse_transform(sy[h].transform(y)), y)
    x = samples[FEATURE_COLUMNS]
    np.testing.assert_allclose(sx.inverse_transform(sx.transform(x)), x, atol=1e-10)
    truth = truth_table(samples)
    keys = ["station", "issued_at", "horizon", "pollutant"]
    joined = baselines.sample(frac=1, random_state=3).merge(truth, on=keys, validate="many_to_one")
    assert len(joined) == len(samples) * 18
    chosen = joined[(joined.station == 4) & (joined.issued_at == TEST)
                    & (joined.horizon == 6) & (joined.pollutant == "no2")]
    assert len(chosen) == 2 and chosen.y_true.eq(features.loc[11, "y_no2_6h"]).all()


def test_outside_hours_and_crossing_targets_are_distinct():
    from airguard.features.split import select_samples

    features, baselines = fixtures()
    extra = features.iloc[[0, 0, 0, 0, 0]].copy()
    extra["issued_at"] = [
        START - pd.Timedelta(hours=1), VAL - pd.Timedelta(hours=24),
        TEST - pd.Timedelta(hours=24), END - pd.Timedelta(hours=24), END,
    ]
    samples, audit = select_samples(pd.concat([features, extra]), baselines)
    assert len(samples) == 18
    assert audit.hours.sum() == 21
    assert audit.cross_boundary.sum() == 3
    assert audit.kept.sum() == 18


def test_export_rejects_missing_test_station(tmp_path):
    from airguard.features.split import run

    features, baselines = fixtures()
    directory = tmp_path / "data" / "processed"
    directory.mkdir(parents=True)
    features.loc[(features.station == 1) & (features.issued_at == TEST), "ready"] = False
    features.to_parquet(directory / "features.parquet", index=False)
    baselines.to_parquet(directory / "baselines.parquet", index=False)
    with pytest.raises(ValueError, match="Test"):
        run(tmp_path)
    assert not (directory / "samples.parquet").exists()


def test_single_window_matches_main_filters_and_boundaries():
    from airguard.features.split import select_samples, select_window

    features, baselines = fixtures()
    features.loc[2, "ready"] = False
    features.loc[5, "y_o3_24h"] = np.nan
    baselines = baselines.drop(index=8 * 18 + 1)
    for h in (24, 25):
        hour = END - pd.Timedelta(hours=h)
        features = pd.concat([features, features.iloc[[11]].assign(issued_at=hour)])
        extra = baselines[(baselines.station == 4) & (baselines.issued_at == TEST)]
        baselines = pd.concat([baselines, extra.assign(issued_at=hour)])
    main, report = select_samples(features, baselines)
    window, audit = select_window(features, baselines, start=TEST, stop=END, name="test")
    pd.testing.assert_frame_equal(window, main[main.split == "test"].reset_index(drop=True))
    pd.testing.assert_frame_equal(audit, report[report.split == "test"].reset_index(drop=True))
    assert window.issued_at.min() == TEST
    assert window.issued_at.max() == END - pd.Timedelta(hours=25)
    assert audit.cross_boundary.sum() == 1
    assert len(window) == 4


def test_temporal_export_uses_frozen_model_and_separate_files(tmp_path, monkeypatch):
    from airguard.config import TEMPORAL_PERIOD
    from airguard.features import split, temporal
    from airguard.models import linear_baseline

    directory = tmp_path / "data" / "processed"
    directory.mkdir(parents=True)
    features, baselines = fixtures()
    start = pd.Timestamp(TEMPORAL_PERIOD[0], tz=TIMEZONE)

    def with_later_rows(table):
        later = table[table.issued_at.eq(TEST) & table.station.isin([2, 3, 4, 6])]
        return pd.concat([table, later.assign(issued_at=start)], ignore_index=True)

    features = with_later_rows(features)
    baselines = with_later_rows(baselines)
    baselines["y_pred"] = 1.
    baselines["source_time"] = baselines.issued_at
    features[list(POLLUTANTS)] = 1.
    features.to_parquet(directory / "features.parquet", index=False)
    baselines.to_parquet(directory / "baselines.parquet", index=False)
    split.run(tmp_path)
    linear_baseline.run(tmp_path)
    artifact = tmp_path / "models" / "linear.json"
    frozen = {p: p.read_bytes() for p in [artifact, *directory.iterdir()]}
    monkeypatch.setattr(linear_baseline, "fit_linear_regression", lambda *_: pytest.fail("Fit lại"))
    temporal.run(tmp_path)
    assert all(p.read_bytes() == value for p, value in frozen.items())
    rows = pd.read_parquet(directory / "temporal_test.parquet")
    assert rows.issued_at.eq(start).all() and rows.split.eq("temporal_test").all()
    assert rows.station.tolist() == [2, 3, 4, 6]
    result = pd.read_parquet(directory / "quan_temporal_test.parquet")
    assert result.groupby("model").size().to_dict() == {
        "persistence": 36, "same_hour": 36, "linear": 36,
    }
    assert result.groupby(["station", "horizon", "pollutant"]).y_true.nunique().eq(1).all()
    missing_station = features.issued_at.eq(start) & features.station.eq(3)
    features.loc[~missing_station].to_parquet(directory / "features.parquet", index=False)
    with pytest.raises(ValueError, match="Độ phủ"):
        temporal.run(tmp_path)
    features.to_parquet(directory / "features.parquet", index=False)
    baselines.loc[baselines.issued_at.eq(start), "source_time"] = start + pd.Timedelta(hours=1)
    baselines.to_parquet(directory / "baselines.parquet", index=False)
    with pytest.raises(ValueError, match="sau giờ phát"):
        temporal.run(tmp_path)
    artifact.write_text("{}")
    with pytest.raises(ValueError, match="khác cấu hình"):
        temporal.run(tmp_path)
