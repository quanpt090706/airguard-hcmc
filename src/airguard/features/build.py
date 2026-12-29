"""Tạo đặc trưng theo giờ phát và nhãn tương lai cho từng trạm."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airguard.config import HISTORY_HOURS, HORIZONS, POLLUTANTS, STATIONS
from airguard.data.clean import INPUTS, model_tables, to_hourly_grid
from airguard.data.load import KEYS, validate_hourly, validate_keys

LAGS = (1, 3, 6, 12)
WINDOWS = (3, 6, HISTORY_HOURS)
FEATURE_COLUMNS = [
    *INPUTS,
    *(f"{p}_lag_{h}h" for h in LAGS for p in INPUTS),
    *(f"{p}_mean_{h}h" for h in WINDOWS for p in INPUTS),
    "hour",
    *(f"station_{s}" for s in STATIONS),
]


def target_columns(horizons: tuple[int, ...] = HORIZONS) -> list[str]:
    """Thứ tự nhãn theo mốc, sau đó theo thứ tự chất trong cấu hình."""
    return [f"y_{p}_{h}h" for h in horizons for p in POLLUTANTS]


def _from_observations(obs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đưa bảng số đo chưa điền lên lưới giờ và áp dụng các cờ có sẵn."""
    if "ready" in obs or "previous_pm25" in obs:
        raise ValueError("Cần truyền labels riêng cho đầu vào đã điền thiếu")
    grid = to_hourly_grid(obs)
    for p in POLLUTANTS:
        key = f"fault_{p}"
        if key in grid:
            grid[key] = grid[key].eq(True).fillna(False)
        else:
            grid[key] = grid.anomaly.eq(p).fillna(False) if "anomaly" in grid else False
    return model_tables(grid)


def _predictors(inputs: pd.DataFrame) -> pd.DataFrame:
    """X tại t gồm số hiện tại và lịch sử được phép sử dụng tại t."""
    current = inputs[INPUTS]
    previous = inputs[[f"previous_{p}" for p in INPUTS]].rename(
        columns=lambda name: name.removeprefix("previous_")
    )
    history = previous.groupby(inputs.station)
    blocks = [current]
    # previous_* tại t đã trỏ đến t-1, nên chỉ dịch thêm h-1 hàng trong trạm.
    for h in LAGS:
        blocks.append(history.shift(h - 1).add_suffix(f"_lag_{h}h"))
    for h in WINDOWS:
        total = history.transform(lambda group: group.rolling(h - 1).sum())
        blocks.append(((total + current) / h).add_suffix(f"_mean_{h}h"))

    calendar = pd.DataFrame({"hour": inputs.time.dt.hour})
    for station in STATIONS:
        calendar[f"station_{station}"] = inputs.station.eq(station).astype("int8")
    return pd.concat([*blocks, calendar], axis=1)[FEATURE_COLUMNS]


def build_features(
    obs: pd.DataFrame, horizons: tuple[int, ...], *, labels: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Một dòng mỗi trạm–giờ, giữ nguyên các nhãn thiếu.

    Dùng bảng số đo gốc có cờ hoặc truyền inputs và labels tách riêng từ mục 2.
    Chưa lọc ready, biên tập hay điều kiện của các baseline ở bước này.
    """
    if not horizons or len(set(horizons)) != len(horizons) or any(
        type(h) is not int or h <= 0 for h in horizons
    ):
        raise ValueError("Các mốc dự báo phải là số giờ nguyên dương, không trùng nhau")
    if labels is None:
        inputs, labels = _from_observations(obs)
    else:
        inputs = obs.reset_index(drop=True)
        validate_hourly(inputs)
        validate_keys(labels)
        # Ghép khóa trước khi dịch, không phụ thuộc thứ tự hai file Parquet.
        ordered = inputs[KEYS].merge(
            labels[KEYS + list(POLLUTANTS)], on=KEYS, how="inner", validate="one_to_one"
        )
        if len(ordered) != len(inputs) or len(ordered) != len(labels):
            raise ValueError("Khóa trạm và giờ của inputs và labels không khớp")
        labels = ordered

    keys = inputs[KEYS + ["ready"]].rename(columns={"time": "issued_at"})
    by_station = labels.groupby("station")[list(POLLUTANTS)]
    targets = [by_station.shift(-h).set_axis(target_columns((h,)), axis=1) for h in horizons]
    return pd.concat([keys, _predictors(inputs), *targets], axis=1)


def run(root: Path) -> None:
    """Tái tạo bảng trung gian và số lượng nhãn theo trạm từ kết quả mục 2."""
    processed = root / "data" / "processed"
    inputs = pd.read_parquet(processed / "inputs.parquet")
    labels = pd.read_parquet(processed / "labels.parquet")
    table = build_features(inputs, HORIZONS, labels=labels)
    if table.loc[table.ready, FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Có dòng ready thiếu đặc trưng")
    table.to_parquet(processed / "features.parquet", index=False)

    missing = table[target_columns()].isna().sum(axis=1)
    counts = pd.DataFrame({
        "station": table.station,
        "hours": 1,
        "ready": table.ready,
        "ready_all_targets": table.ready & missing.eq(0),
        "ready_missing_one": table.ready & missing.eq(1),
        "ready_missing_multiple": table.ready & missing.gt(1),
    }).groupby("station").sum()
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    counts.to_csv(reports / "feature_coverage.csv")
    print(f"{len(table):,} giờ theo trạm, {len(FEATURE_COLUMNS)} đặc trưng, "
          f"{len(target_columns())} nhãn, {counts.ready_all_targets.sum():,} giờ đủ X và Y.")


if __name__ == "__main__":
    run(Path.cwd())
