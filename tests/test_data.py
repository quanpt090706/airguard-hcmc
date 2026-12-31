"""Kiểm tra dữ liệu đầu vào bằng các bảng nhỏ, không cần kết nối mạng."""

import json
from io import BytesIO

import pandas as pd
import pytest

from airguard.config import PERIODS
from airguard.data import weather
from airguard.data.clean import to_hourly_grid
from airguard.data.load import load_healthyair

TZ = "Asia/Ho_Chi_Minh"


def csv_path(tmp_path, rows):
    path = tmp_path / "healthyair.csv"
    path.write_text("Station_No,date,PM2.5,NO2,O3\n" + rows)
    return path


def test_local_dates_and_station_grids(tmp_path):
    path = csv_path(tmp_path, (
        "1,03-04-2021 02:00,0,,8\n"
        "2,03-04-2021 00:00,7,3,9\n"
        "1,03-04-2021 00:00,1,2,3\n"
    ))
    raw = load_healthyair(path)
    assert list(raw) == ["station", "time", "pm25", "no2", "o3"]
    grid = to_hourly_grid(raw)
    assert grid.station.tolist() == [1, 1, 1, 2]
    assert grid.time.iloc[:3].tolist() == list(pd.date_range("2021-04-03", periods=3, freq="h", tz=TZ))
    assert grid.loc[1, ["pm25", "no2", "o3"]].isna().all()
    assert grid.pm25.iloc[2] == 0 and pd.isna(grid.no2.iloc[2])
    assert grid.pm25.iloc[3] == 7


@pytest.mark.parametrize("rows", [
    "1,03-04-2021 00:00,1,2,3\n" * 2,
    "1,03-04-2021 00:30,1,2,3\n",
    "1,,1,2,3\n",
    "7,03-04-2021 00:00,1,2,3\n",
])
def test_invalid_keys(tmp_path, rows):
    with pytest.raises(ValueError):
        load_healthyair(csv_path(tmp_path, rows))


def test_merge_preserves_unmatched_hours_and_stations():
    t = pd.Timestamp("2021-04-03", tz=TZ)
    obs = pd.DataFrame({"station": [2, 1, 1], "time": [t, t, t + pd.Timedelta(hours=1)]})
    wx = obs.iloc[[1, 0]].assign(temperature=[21, 25], humidity=80, rain=0, wind_speed=3)
    merged = weather.merge_weather(obs, wx)
    pd.testing.assert_frame_equal(merged[["station", "time"]], obs)
    assert merged.temperature.iloc[:2].tolist() == [25, 21]
    assert pd.isna(merged.temperature.iloc[2])
    with pytest.raises(ValueError):
        weather.merge_weather(obs, pd.concat([wx, wx]))
    with pytest.raises(ValueError):
        weather.merge_weather(pd.concat([obs, obs]), wx)


def hourly_payload():
    return {
        "latitude": 10.75, "longitude": 106.5, "timezone": TZ, "utc_offset_seconds": 25200,
        "hourly_units": {"time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%",
                         "wind_speed_10m": "m/s", "rain": "mm"},
        "hourly": {"time": [f"2021-04-03T{h:02d}:00" for h in range(24)],
                   "temperature_2m": [25] * 24, "relative_humidity_2m": [80] * 24,
                   "wind_speed_10m": [3.6] * 24, "rain": [0.1] * 24},
    }


def test_download_then_offline(tmp_path, monkeypatch):
    payload = hourly_payload()
    calls = []

    def respond(url, timeout):
        calls.append(url)
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    path = weather.download_open_meteo(2, "2021-04-03", "2021-04-03", tmp_path)
    frame = weather.read_open_meteo(2, "2021-04-03", "2021-04-03", tmp_path)
    assert len(calls) == 1 and "wind_speed_unit=ms" in calls[0]
    assert json.loads(path.read_bytes()) == payload
    assert len(frame) == 24 and frame.station.eq(2).all()
    assert frame.wind_speed.eq(3.6).all() and frame.rain.eq(0.1).all()
    assert str(frame.time.dt.tz) == TZ
    path.with_suffix(".request.json").write_text("{}")
    with pytest.raises(ValueError):
        weather.read_open_meteo(2, "2021-04-03", "2021-04-03", tmp_path)


@pytest.mark.parametrize("problem", ["timezone", "hours", "unit"])
def test_invalid_response_not_cached(tmp_path, monkeypatch, problem):
    payload = hourly_payload()
    if problem == "timezone":
        payload["utc_offset_seconds"] = 0
    elif problem == "hours":
        payload["hourly"]["time"][2] = payload["hourly"]["time"][1]
    else:
        payload["hourly_units"]["wind_speed_10m"] = "km/h"
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: BytesIO(json.dumps(payload).encode()))
    with pytest.raises(ValueError):
        weather.download_open_meteo(2, "2021-04-03", "2021-04-03", tmp_path)
    assert not list(tmp_path.iterdir())


def test_quality_separates_absent_rows_missing_cells_and_zeros(tmp_path):
    from airguard.data.prepare import station_quality

    raw = load_healthyair(csv_path(tmp_path, (
        "1,03-04-2021 00:00,0,2,3\n"
        "1,03-04-2021 03:00,5,,9\n"
        "1,03-04-2021 05:00,2,4,\n"
    )))
    summary = station_quality(raw)
    assert summary["missing_hours"] == 3 and summary["longest_gap_hours"] == 2
    assert summary["zero_pm25"] == 1 and summary["missing_pm25"] == 0
    assert summary["missing_no2"] == summary["missing_o3"] == 1
    assert summary["last_complete"] == raw.time.min()
    assert summary["last_row"] == raw.time.max()


def test_counts_exclude_cross_boundary_and_missing_targets():
    from airguard.data.prepare import sample_counts

    boundary = pd.Timestamp(PERIODS[1], tz=TZ)
    hours = pd.date_range(boundary - pd.Timedelta(hours=26), periods=27, freq="h")
    grid = pd.DataFrame({"station": 1, "time": hours, "pm25": 0, "no2": 3.0, "o3": 5})
    # Giờ đầu thiếu nhãn +6h; giờ kế đủ; giờ sau có nhãn +24h vượt biên Train.
    grid.loc[6, "no2"] = float("nan")
    counts = sample_counts(grid)
    train = counts[(counts.scenario == "proposed") & (counts.split == "train")].iloc[0]
    assert train.station_1 == train.total == 1
