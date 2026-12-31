"""Các bộ cột tích lũy trên cùng bảng mẫu của nhóm."""

from pathlib import Path

from airguard.config import POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, LAGS, WINDOWS
from airguard.features.split import load_dataset

CURRENT = list(POLLUTANTS)
LAGGED = CURRENT + [f"{p}_lag_{h}h" for h in LAGS for p in POLLUTANTS]
ROLLING = LAGGED + [f"{p}_mean_{h}h" for h in WINDOWS for p in POLLUTANTS]
GROUPS = {
    "current": CURRENT,
    "lags": LAGGED,
    "rolling": ROLLING,
    "weather": [c for c in FEATURE_COLUMNS if c != "hour" and not c.startswith("station_")],
    "full": FEATURE_COLUMNS,
}


def load_ablation(directory: Path, *, scaled: bool = False):
    """Trả về mẫu chung và các ma trận X cùng chỉ mục, theo thứ tự thí nghiệm."""
    samples, sx, _ = load_dataset(directory)
    features = samples[FEATURE_COLUMNS]
    if scaled:
        features = sx.transform(features)
    return samples, {name: features[columns] for name, columns in GROUPS.items()}


if __name__ == "__main__":
    import json

    print(json.dumps(GROUPS, indent=2))
