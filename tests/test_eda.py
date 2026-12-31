"""Chạy riêng các ô tính toán trên dữ liệu giả, không cần file Parquet hay Jupyter."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airguard.config import PERIODS, POLLUTANTS
from airguard.data.anomalies import flag_sensor_faults
from airguard.data.clean import INPUTS
from airguard.data.load import TIMEZONE


def calculate(grid, *steps, raw=None):
    """Chọn theo ID ô để thêm nhận xét hoặc di chuyển biểu đồ không ảnh hưởng test."""
    path = Path(__file__).parents[1] / "notebooks" / "01_eda.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    scope = dict(pd=pd, np=np, root=path.parents[1], grid=grid, raw=grid if raw is None else raw,
                 air=list(POLLUTANTS), weather=[p for p in INPUTS if p not in POLLUTANTS],
                 names=POLLUTANTS, stations={})
    for step in ("train-grid", *steps):
        exec(compile(cells[step], f"{path}#{step}", "exec"), scope)
    return scope


def measurements():
    return pd.DataFrame({
        "station": 1,
        "time": pd.date_range(end=PERIODS[1], periods=7, freq="h", tz=TIMEZONE),
        "pm25": [0., 1., np.nan, 3., 4., 5., 900.],
        "no2": [4., 3., np.nan, 1., 0., 0., 900.],
        "o3": [np.nan, 2., np.nan, 6., 8., 10., 900.],
        "temperature": 25., "humidity": 70., "wind_speed": 2., "rain": 0.,
    })


def test_coverage_distinguishes_gaps_cells_and_zeros_and_excludes_validation():
    grid = measurements()
    result = calculate(grid, "distribution", "coverage", raw=grid.drop(index=2))
    assert (result["start"], result["stop"]) == PERIODS[:2]
    assert result["daily"].to_dict("records") == [
        dict(station=1, day=grid.time.iloc[0].strftime("%Y-%m-%d"), hours=6, absent=1, partial=1)
    ]
    pm = result["summary"].loc["pm25"]
    assert (pm["count"], pm.zeros, pm.missing, pm["mean"], pm["50%"], pm.MAD) == (5, 1, 1, 2.6, 3, 2)
    assert result["summary"].loc["o3", "missing"] == 2


def test_eda_rejects_mismatched_source():
    grid = measurements()
    with pytest.raises(AssertionError, match="pm25"):
        calculate(grid, raw=grid.assign(pm25=10.))


def test_pairwise_correlation_uses_shared_measurements_only():
    result = calculate(measurements(), "distribution", "correlations")
    assert result["pair_counts"].loc["o3", "pm25"] == 4
    assert result["corr"].loc["o3", "pm25"] == pytest.approx(1)
    assert pd.isna(result["corr"].loc["rain", "pm25"])


def test_lags_respect_hours_and_stations():
    first = measurements().iloc[:6]
    other = first.assign(station=2, pm25=7.)
    data = pd.concat([first, other], ignore_index=True)
    lags = calculate(data, "lags")["lags"].set_index(["station", "pollutant", "lag_hours"])
    assert lags.loc[(1, "pm25", 1), "n"] == 3
    assert lags.loc[(1, "pm25", 2), "n"] == 2
    assert lags.loc[(1, "pm25", 2), "r"] == pytest.approx(1)
    assert lags.loc[(2, "pm25", 1), "n"] == 5
    assert pd.isna(lags.loc[(2, "pm25", 1), "r"])
    with pytest.raises(AssertionError, match="Lưới giờ"):
        calculate(first.drop(index=2))


def test_cleaning_matches_pipeline_without_future_confirmation():
    # Hai đỉnh hiếm trên nền ổn định, đỉnh sau chỉ quay về mức cũ khi sang Validation.
    data = pd.DataFrame({
        "station": 1, "time": pd.date_range(end=PERIODS[1], periods=721, freq="h", tz=TIMEZONE),
        **dict.fromkeys(INPUTS, 10.),
    })
    data.loc[[1, 719], "pm25"] = 100.
    result = calculate(data, "cleaning")
    flagged = flag_sensor_faults(data)
    for p in POLLUTANTS:
        assert result["fault"][p].equals(flagged.loc[:719, f"fault_{p}"])
    assert result["candidate"].pm25.sum() == 2
    assert result["fault"].index[result["fault"].pm25].tolist() == [1]
