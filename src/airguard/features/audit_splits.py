"""Sàng lọc mốc thời gian trên dữ liệu đã xử lý theo mốc chính thức."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airguard.config import PERIODS, STATIONS
from airguard.features.split import SPLITS, select_samples
from airguard.models.baselines import FORECAST_KEYS

SCENARIOS = {
    "current": PERIODS,
    "previous_may01_test_jun01": (
        "2021-02-23",
        "2021-05-01",
        "2021-06-01",
        "2021-07-28",
    ),
    "train_may10_test_jun01": ("2021-02-23", "2021-05-10", "2021-06-01", "2021-07-28"),
    "train_may10_test_jun05": ("2021-02-23", "2021-05-10", "2021-06-05", "2021-07-28"),
    "train_may15_test_jun05": ("2021-02-23", "2021-05-15", "2021-06-05", "2021-07-28"),
    "train_jun01_test_jul01": ("2021-02-23", "2021-06-01", "2021-07-01", "2021-07-28"),
}


def audit(root: Path) -> pd.DataFrame:
    """Số mốc khác chỉ để sàng lọc; đổi chính thức phải xử lý lại từ đầu."""
    processed = root / "data" / "processed"
    features = pd.read_parquet(processed / "features.parquet")
    baselines = pd.read_parquet(
        processed / "baselines.parquet",
        columns=[*FORECAST_KEYS, "model", "y_pred"],
    )
    rows = []
    for scenario, periods in SCENARIOS.items():
        samples, _ = select_samples(features, baselines, periods=periods)
        total = len(samples)
        for split, start, stop in zip(SPLITS, periods, periods[1:]):
            part = samples.loc[samples.split.eq(split)]
            counts = part.station.value_counts().reindex(STATIONS, fill_value=0)
            rows.append(
                {
                    "scenario": scenario,
                    "split": split,
                    "start_inclusive": start,
                    "stop_exclusive": stop,
                    "n": len(part),
                    "fraction": len(part) / total,
                    **{
                        f"station_{station}": int(counts[station])
                        for station in STATIONS
                    },
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = audit(Path.cwd())
    result.to_csv("reports/split_options.csv", index=False)
    print(result.to_string(index=False))
