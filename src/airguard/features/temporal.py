"""Xuất kỳ đánh giá mở rộng và ba dự báo đối chiếu từ các bước đã khóa."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from airguard.config import HORIZONS, PERIODS, TEMPORAL_PERIOD
from airguard.data.load import TIMEZONE
from airguard.features.split import BASELINES, KEYS, load_dataset, select_window
from airguard.models.linear_baseline import handoff_table, predict_linear

TEMPORAL_STATIONS = (2, 3, 4, 6)


def run(root: Path) -> None:
    directory = root / "data" / "processed"
    samples, _, _ = load_dataset(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    bundle = json.loads((root / "models" / "linear.json").read_text(encoding="utf-8"))
    if any(bundle.get(k) != v for k, v in metadata.items()):
        raise ValueError("Mô hình Linear và metadata.json khác cấu hình")

    start, stop = pd.DatetimeIndex(TEMPORAL_PERIOD, tz=TIMEZONE)
    last_target = samples.issued_at.max() + pd.Timedelta(hours=max(HORIZONS))
    if start < pd.Timestamp(PERIODS[-1], tz=TIMEZONE) or last_target >= start:
        raise ValueError("Kỳ mở rộng trùng kỳ chính")

    # Tái sử dụng cả lịch sử trước ngày đầu kỳ đã có trong hai bảng này.
    filters = [("issued_at", ">=", start), ("issued_at", "<", stop)]
    features = pd.read_parquet(directory / "features.parquet", filters=filters)
    baselines = pd.read_parquet(directory / "baselines.parquet", filters=filters)
    rows, audit = select_window(
        features, baselines, start=start, stop=stop, name="temporal_test",
    )
    if set(rows.station) != set(TEMPORAL_STATIONS):
        raise ValueError("Độ phủ kỳ mở rộng thay đổi, cần kiểm tra lại các trạm")
    baselines = baselines.loc[baselines.model.isin(BASELINES)].merge(
        rows[KEYS], on=KEYS, validate="many_to_one"
    )
    if baselines.source_time.isna().any() or baselines.source_time.gt(baselines.issued_at).any():
        raise ValueError("Thiếu giờ nguồn hoặc baseline dùng số đo sau giờ phát")
    output = handoff_table(rows, predict_linear(rows, bundle), baselines)

    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    rows.to_parquet(directory / "temporal_test.parquet", index=False)
    output.to_parquet(directory / "quan_temporal_test.parquet", index=False)
    audit.to_csv(reports / "temporal_counts.csv", index=False)
    print(f"temporal_test · {len(rows):,} mẫu, {len(output):,} dòng dự báo")


if __name__ == "__main__":
    run(Path.cwd())
