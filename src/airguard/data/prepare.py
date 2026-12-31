"""Kiểm kê HealthyAir và ghép ERA5. Chạy với --download để tải dữ liệu lần đầu."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from airguard.config import HORIZONS, PERIODS, POLLUTANTS, STATIONS, TEMPORAL_PERIOD
from airguard.data.clean import to_hourly_grid
from airguard.data.load import TIMEZONE, load_healthyair
from airguard.data.weather import FIELDS, download_open_meteo, merge_weather, read_open_meteo

POLLUTANT_COLUMNS = list(POLLUTANTS)
WEATHER_COLUMNS = list(FIELDS.values())


def station_quality(rows: pd.DataFrame) -> dict:
    """Ô thiếu chỉ đếm trên dòng gốc. Khoảng trống đếm giờ không có dòng."""
    times = rows.time.sort_values()
    hour = pd.Timedelta(hours=1)
    span = (times.max() - times.min()) // hour + 1
    gaps = times.diff().dropna() // hour - 1
    values = rows[POLLUTANT_COLUMNS]
    complete = values.notna().all(axis=1)
    return {
        "raw_rows": len(rows),
        "missing_hours": span - len(rows),
        "longest_gap_hours": int(gaps.max()) if len(gaps) else 0,
        **{f"missing_{key}": values[key].isna().sum() for key in POLLUTANTS},
        **{f"zero_{key}": values[key].eq(0).sum() for key in POLLUTANTS},
        "complete_rows": complete.sum(),
        "last_complete": rows.loc[complete, "time"].max(),
        "last_row": times.max(),
    }


def sample_counts(grid: pd.DataFrame) -> pd.DataFrame:
    """Đếm độ phủ nhãn trên lưới giờ gốc, chưa tạo đặc trưng hoặc chia tập học."""
    complete = grid[POLLUTANT_COLUMNS].notna().all(axis=1)
    by_station = complete.groupby(grid.station)
    eligible = complete.copy()
    for horizon in HORIZONS:
        eligible &= by_station.shift(-horizon, fill_value=False)

    # Các phương án chỉ so sánh độ phủ, không dùng điểm mô hình.
    periods = {
        "proposed": PERIODS,
        "later": ("2021-02-23", "2021-06-01", "2021-07-01", "2021-07-28"),
        "pilot": ("2021-02-23", "2021-06-01", "2021-07-01", "2021-07-16"),
        "late_test": ("2021-02-23", "2022-01-01", *TEMPORAL_PERIOD),
    }
    last_target = grid.time + pd.Timedelta(hours=max(HORIZONS))
    counts = []
    for name, dates in periods.items():
        bounds = pd.DatetimeIndex(dates, tz=TIMEZONE)
        for split, start, stop in zip(("train", "validation", "test"), bounds, bounds[1:]):
            keep = eligible & grid.time.ge(start) & last_target.lt(stop)
            counts.append({
                "scenario": name, "split": split, "start": start.date(),
                "stop_exclusive": stop.date(),
                **{f"station_{s}": (keep & grid.station.eq(s)).sum() for s in STATIONS},
                "total": keep.sum(),
            })
    return pd.DataFrame(counts)


def prepare(root: Path, download: bool = False) -> None:
    raw_dir = root / "data" / "raw"
    cache = raw_dir / "open_meteo"
    raw = load_healthyair(raw_dir / "healthyair" / "Air_Quality_Ho_Chi_Minh_City.csv")
    if set(raw.station) != set(STATIONS):
        raise ValueError("CSV không đủ các trạm trong cấu hình")
    grid = to_hourly_grid(raw)

    def weather_for(station: int, start: str, end: str) -> pd.DataFrame:
        if download:
            download_open_meteo(station, start, end, cache)
        return read_open_meteo(station, start, end, cache)

    first_day = raw.time.min().date().isoformat()
    weather_for(2, first_day, first_day)  # Kiểm tra đủ 24 giờ trước khi tải chuỗi dài.
    weather = []
    quality = []
    for station, rows in raw.groupby("station"):
        start = rows.time.min().date().isoformat()
        end = rows.time.max().date().isoformat()
        frame = weather_for(station, start, end)
        weather.append(frame)
        lat, lon = frame.attrs["grid"]
        quality.append({"station": station, **station_quality(rows),
                        "grid_latitude": lat, "grid_longitude": lon})

    weather_table = pd.concat(weather, ignore_index=True)
    merged = merge_weather(grid, weather_table.assign(matched=True))
    summary = pd.DataFrame(quality).set_index("station")
    summary["grid_hours"] = grid.groupby("station").size()
    summary["merged_hours"] = merged.groupby("station").size()
    summary["matched_hours"] = merged.pop("matched").notna().groupby(merged.station).sum()
    summary["match_fraction"] = summary.matched_hours / summary.grid_hours
    summary["missing_weather_hours"] = merged[WEATHER_COLUMNS].isna().any(axis=1).groupby(merged.station).sum()
    if not summary.grid_hours.equals(summary.merged_hours):
        raise ValueError("Số dòng theo trạm đã thay đổi sau khi ghép")

    processed = root / "data" / "processed"
    reports = root / "reports"
    processed.mkdir(parents=True, exist_ok=True)
    reports.mkdir(exist_ok=True)
    merged.to_parquet(processed / "hourly_weather.parquet", index=False)
    summary.to_csv(reports / "data_quality.csv")
    sample_counts(grid).to_csv(reports / "sample_coverage.csv", index=False)
    print(f"{len(raw):,} dòng gốc, {len(grid):,} giờ theo trạm, "
          f"{summary.matched_hours.sum():,} giờ khớp thời tiết.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Tải lại ERA5 và lưu truy vấn")
    prepare(Path.cwd(), download=parser.parse_args().download)
