"""Tải và ghép thời tiết ERA5 theo giờ địa phương."""

from __future__ import annotations

import json
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from airguard.config import STATIONS
from airguard.data.load import KEYS, TIMEZONE, validate_keys

API = "https://archive-api.open-meteo.com/v1/archive"
FIELDS = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity",
          "wind_speed_10m": "wind_speed", "rain": "rain"}
UNITS = {"time": "iso8601", "temperature_2m": "°C", "relative_humidity_2m": "%",
         "wind_speed_10m": "m/s", "rain": "mm"}


def _request(station_id: int, start: str, end: str, out_dir: Path) -> tuple[Path, dict]:
    station = STATIONS[station_id]
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last:
        raise ValueError("Ngày bắt đầu sau ngày kết thúc")
    path = out_dir / f"station_{station_id}_{first}_{last}.json"
    params = {
        "latitude": station.latitude, "longitude": station.longitude,
        "start_date": start, "end_date": end, "hourly": ",".join(FIELDS),
        "wind_speed_unit": "ms", "timezone": TIMEZONE, "models": "era5",
    }
    return path, {"station": station_id, "endpoint": API, "params": params}


def _parse(payload: dict, request: dict) -> pd.DataFrame:
    if payload.get("timezone") != TIMEZONE or payload.get("utc_offset_seconds") != 25200:
        raise ValueError("Sai múi giờ Open-Meteo")
    if payload.get("hourly_units") != UNITS:
        raise ValueError("Sai đơn vị Open-Meteo")
    params = request["params"]
    stop = date.fromisoformat(params["end_date"]) + timedelta(days=1)
    expected = pd.date_range(params["start_date"], stop, inclusive="left", freq="h", tz=TIMEZONE)
    hourly = payload["hourly"]
    times = pd.to_datetime(hourly["time"], format="%Y-%m-%dT%H:%M").tz_localize(TIMEZONE)
    if not times.equals(expected):
        raise ValueError("Dãy giờ Open-Meteo không khớp với yêu cầu")
    df = pd.DataFrame({"station": request["station"], "time": times})
    for source, column in FIELDS.items():
        df[column] = pd.to_numeric(hourly[source], errors="raise")
    df.attrs["grid"] = (payload["latitude"], payload["longitude"])
    return df


def download_open_meteo(station_id: int, start: str, end: str, out_dir: Path) -> Path:
    """Lưu phản hồi gốc và thông tin truy vấn sau khi kiểm tra."""
    path, request = _request(station_id, start, end, out_dir)
    url = API + "?" + urlencode(request["params"], safe=",")
    with urllib.request.urlopen(url, timeout=90) as response:
        raw = response.read()
    _parse(json.loads(raw), request)
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.with_suffix(".request.json").write_text(json.dumps(request, indent=2) + "\n")
    return path


def read_open_meteo(station_id: int, start: str, end: str, out_dir: Path) -> pd.DataFrame:
    """Đọc ngoại tuyến, từ chối dữ liệu lưu với tọa độ hoặc tham số khác."""
    path, request = _request(station_id, start, end, out_dir)
    if json.loads(path.with_suffix(".request.json").read_bytes()) != request:
        raise ValueError(f"Thông tin truy vấn không khớp với {path.name}")
    return _parse(json.loads(path.read_bytes()), request)


def merge_weather(obs: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Giữ mọi giờ của lưới quan trắc. Điền thiếu riêng ở bước tạo đầu vào."""
    validate_keys(obs)
    validate_keys(weather)
    return obs.merge(weather, on=KEYS, how="left", validate="one_to_one", suffixes=(False, False))
