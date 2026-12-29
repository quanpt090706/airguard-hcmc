"""Kiểm tra quy tắc làm sạch và xuất dữ liệu sau khi chạy airguard.data.prepare."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airguard.config import PERIODS, POLLUTANTS
from airguard.data.anomalies import (
    JUMP_QUANTILE, fit_thresholds, flag_sensor_faults, mask_faulty,
)
from airguard.data.clean import INPUTS, model_tables
from airguard.data.load import KEYS

OBS_COLUMNS = [*KEYS, *INPUTS, "anomaly", "anomaly_reason"]


def profile_train(train: pd.DataFrame) -> pd.DataFrame:
    """Thống kê chuỗi bằng 0 và chuỗi lặp khác 0. Giờ trống ngắt chuỗi."""
    rows = []
    for p in POLLUTANTS:
        values = train[p]
        previous = train.groupby("station")[p].shift()
        delta = (values - previous).abs()
        run = values.ne(previous).cumsum()
        zeros = values[values.eq(0)].groupby(run).size()
        repeated = values[values.notna() & values.ne(0)].groupby(run).size()
        rows.append({
            "pollutant": p, "pairs": delta.count(), "median_abs_change": delta.median(),
            "return_q75": delta.quantile(0.75), "jump_q99": delta.quantile(0.99),
            "jump_q995": delta.quantile(JUMP_QUANTILE), "zero_hours": zeros.sum(),
            "zero_runs": len(zeros), "longest_zero": int(zeros.max()) if len(zeros) else 0,
            "constant_nonzero_runs_6h": repeated.ge(6).sum(),
            "longest_constant_nonzero": int(repeated.max()) if len(repeated) else 0,
        })
    return pd.DataFrame(rows)


def validation_checks(df: pd.DataFrame) -> pd.DataFrame:
    """So sánh ngưỡng và mô phỏng mất số đo từ 1 đến 3 giờ trên Validation."""
    before_test = df.loc[df.time.lt(PERIODS[2])]
    val = before_test.loc[before_test.time.ge(PERIODS[1])]
    rows = []
    selected = flag_sensor_faults(before_test)
    alternative = flag_sensor_faults(before_test, fit_thresholds(before_test, 0.99))
    for quantile, flagged in ((0.99, alternative), (JUMP_QUANTILE, selected)):
        for p in POLLUTANTS:
            fault = flagged[f"fault_{p}"]
            rows.append({
                "check": "jump_quantile", "parameter": quantile, "pollutant": p,
                "train_flags": fault[flagged.time.lt(PERIODS[1])].sum(),
                "validation_flags": fault.loc[val.index].sum(),
            })
    # Dùng cùng tập giờ đích cho cả ba độ dài khoảng trống.
    for p in POLLUTANTS:
        series = val.groupby("station")[p]
        window = pd.concat([val[p], *(series.shift(h) for h in (1, 2, 3))], axis=1).dropna()
        for h in (1, 2, 3):
            rows.append({
                "check": "age_hours", "parameter": h, "pollutant": p,
                "n": len(window), "mae": (window.iloc[:, 0] - window.iloc[:, h]).abs().mean(),
            })
    for limit in (0, 1, 2, 3):
        inputs, _ = model_tables(selected, limit)
        rows.append({"check": "fill_limit", "parameter": limit, "pollutant": "all",
                     "ready_validation": inputs.ready.loc[val.index].sum()})
    return pd.DataFrame(rows)


def cleaning_counts(flagged: pd.DataFrame, inputs: pd.DataFrame) -> pd.DataFrame:
    """Đếm theo tập, tách số đo gốc khỏi số đo thay thế trong lịch sử."""
    masked = mask_faulty(flagged)
    periods = [("train", PERIODS[0], PERIODS[1]), ("validation", PERIODS[1], PERIODS[2]),
               ("test", PERIODS[2], PERIODS[3]), ("later", PERIODS[3], None)]
    rows = []
    for name, start, stop in periods:
        keep = flagged.time.ge(start)
        if stop:
            keep &= flagged.time.lt(stop)
        for p in POLLUTANTS:
            values = masked.loc[keep, p]
            rows.append({
                "period": name, "pollutant": p, "hours": len(values),
                "candidates": flagged.loc[keep, f"candidate_{p}"].sum(),
                "suspected": flagged.loc[keep, f"fault_{p}"].sum(),
                "valid_labels": values.count(),
                "filled_current": (flagged.loc[keep, p].isna() & inputs.loc[keep, p].notna()).sum(),
                "ready_hours_all_pollutants": inputs.loc[keep, "ready"].sum(),
            })
    return pd.DataFrame(rows)


def run(root: Path) -> None:
    processed = root / "data" / "processed"
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    grid = pd.read_parquet(processed / "hourly_weather.parquet")
    thresholds = fit_thresholds(grid)
    train = grid.loc[grid.time.ge(PERIODS[0]) & grid.time.lt(PERIODS[1])]
    profile_train(train).to_csv(reports / "train_profile.csv", index=False)
    validation_checks(grid).to_csv(reports / "cleaning_validation.csv", index=False)

    flagged = flag_sensor_faults(grid, thresholds)
    inputs, labels = model_tables(flagged)
    cleaning_counts(flagged, inputs).to_csv(reports / "cleaning_counts.csv", index=False)
    flagged[OBS_COLUMNS].to_parquet(processed / "observations.parquet", index=False)
    inputs.to_parquet(processed / "inputs.parquet", index=False)
    labels.to_parquet(processed / "labels.parquet", index=False)
    print(f"{len(grid):,} giờ theo trạm, {flagged.anomaly.ne('').sum()} giờ nghi lỗi, "
          f"{inputs.ready.sum():,} giờ đủ đầu vào trên toàn bộ dữ liệu.")


if __name__ == "__main__":
    run(Path.cwd())
