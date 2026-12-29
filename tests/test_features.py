"""Đối chiếu từng mốc giờ, nguồn nhãn và thông tin có sẵn lúc phát."""

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, POLLUTANTS
from airguard.data.anomalies import flag_sensor_faults
from airguard.data.clean import INPUTS, model_tables
from airguard.data.load import TIMEZONE
from airguard.features.build import build_features


def observations(station=1):
    hours = pd.date_range("2021-04-03 01:00", periods=49, freq="h", tz=TIMEZONE)
    frame = pd.DataFrame({"station": station, "time": hours})
    for offset, name in enumerate(INPUTS):
        frame[name] = (station - 1) * 1000 + offset * 100 + np.arange(len(hours), dtype=float)
    return frame


def test_gap_after_midnight_and_two_stations():
    raw = pd.concat([observations().drop(24), observations(2)], ignore_index=True)
    table = build_features(raw, HORIZONS)
    assert len(table) == 98 and not table.duplicated(["station", "issued_at"]).any()
    midnight = table.iloc[23]
    assert midnight.hour == 0 and midnight.ready
    assert midnight.pm25_lag_1h == 22 and midnight.pm25_lag_12h == 11
    assert midnight.pm25_mean_3h == 22 and midnight.pm25_mean_24h == 11.5
    assert pd.isna(midnight.y_pm25_1h)
    assert midnight.y_pm25_6h == 29 and midnight.y_pm25_24h == 47
    assert not table.iloc[24].ready
    assert table.iloc[25].pm25_lag_1h == 23  # Giờ trống được điền từ giờ liền trước.
    assert pd.isna(table.iloc[48].y_pm25_1h)
    assert pd.isna(table.iloc[49].pm25_lag_1h)
    assert table.iloc[49].y_pm25_1h == 1001


def test_feature_order_and_partial_labels():
    from airguard.features.build import FEATURE_COLUMNS, target_columns

    raw = observations(2)
    raw.loc[29, "o3"] = np.nan
    raw["split"] = "train"
    table = build_features(raw, HORIZONS)
    row = table.iloc[23]
    expected = [*INPUTS, *(f"{p}_lag_{h}h" for h in (1, 3, 6, 12) for p in INPUTS),
                *(f"{p}_mean_{h}h" for h in (3, 6, 24) for p in INPUTS),
                "hour", *(f"station_{s}" for s in range(1, 7))]
    assert FEATURE_COLUMNS == expected
    targets = target_columns(HORIZONS)
    assert list(table) == ["station", "issued_at", "ready", *expected, *targets]
    assert row.station_2 == 1 and sum(row[f"station_{s}"] for s in range(1, 7)) == 1
    assert row[targets].isna().sum() == 1 and pd.isna(row.y_o3_6h)
    for p in INPUTS:
        for h in (3, 6, 24):
            assert row[f"{p}_mean_{h}h"] == raw[p].iloc[24-h:24].mean()
    assert pd.isna(table.iloc[22].pm25_mean_24h)
    assert table.iloc[24].pm25_mean_24h == 1012.5


def test_feature_history_uses_confirmed_values_but_current_does_not():
    from airguard.features.build import FEATURE_COLUMNS

    raw = observations()
    raw.loc[23, "pm25"] = 150
    changed = raw.copy()
    changed.loc[24:, INPUTS] = 9999
    thresholds = {p: (40.0, 5.0) for p in POLLUTANTS}
    a, b = (build_features(flag_sensor_faults(d, thresholds), HORIZONS) for d in (raw, changed))
    pd.testing.assert_frame_equal(a.loc[:23, FEATURE_COLUMNS], b.loc[:23, FEATURE_COLUMNS])
    assert a.pm25.iloc[23] == 150 and a.pm25_mean_3h.iloc[23] == (21 + 22 + 150) / 3
    assert a.pm25_lag_1h.iloc[24] == 22 and b.pm25_lag_1h.iloc[24] == 150
    assert pd.isna(a.y_pm25_1h.iloc[22]) and b.y_pm25_1h.iloc[22] == 150
    assert a.y_pm25_1h.iloc[23] != b.y_pm25_1h.iloc[23]


def test_prepared_tables_align_labels_by_keys():
    raw = observations()
    raw.loc[26, "pm25"] = np.nan
    flagged = flag_sensor_faults(raw, {p: (40.0, 5.0) for p in POLLUTANTS})
    inputs, labels = model_tables(flagged)
    expected = build_features(flagged, (1, 6))
    actual = build_features(inputs, (1, 6), labels=labels.iloc[::-1])
    pd.testing.assert_frame_equal(actual, expected)
    assert pd.isna(actual.y_pm25_1h.iloc[25])
    assert "y_pm25_24h" not in actual
    with pytest.raises(ValueError):
        build_features(inputs, HORIZONS)
    with pytest.raises(ValueError):
        build_features(inputs, HORIZONS, labels=labels.iloc[:-1])


@pytest.mark.parametrize("horizons", [(), (0,), (-1,), (1, 1)])
def test_invalid_horizons(horizons):
    with pytest.raises(ValueError):
        build_features(observations(), horizons)


def test_export_keeps_entire_grid_and_counts_ready_rows(tmp_path):
    from airguard.features.build import run, target_columns

    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    raw = observations()
    raw.loc[47, "o3"] = np.nan
    inputs, labels = model_tables(flag_sensor_faults(raw, {p: (40.0, 5.0) for p in POLLUTANTS}))
    inputs.to_parquet(processed / "inputs.parquet", index=False)
    labels.to_parquet(processed / "labels.parquet", index=False)
    run(tmp_path)
    table = pd.read_parquet(processed / "features.parquet")
    counts = pd.read_csv(tmp_path / "reports" / "feature_coverage.csv").iloc[0]
    assert counts.hours == len(table) == 49
    assert counts.ready == table.ready.sum() == 25
    assert counts.ready_missing_one == 1
    assert table.loc[23, target_columns()].isna().sum() == 1
    assert counts.ready_all_targets == 1
    assert counts.ready_missing_multiple == 23
