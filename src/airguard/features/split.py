"""Chia mẫu chung theo giờ phát, kiểm kê theo trạm và lưu bộ chuẩn hóa Train."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from airguard.config import HORIZONS, PERIODS, PERSISTENCE, POLLUTANTS, STATIONS
from airguard.data.load import TIMEZONE, validate_keys
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.models.baselines import FORECAST_KEYS

SPLITS = ("train", "validation", "test")
KEYS = ["station", "issued_at"]
BASELINES = (PERSISTENCE, "same_hour")
TARGETS = target_columns()


def time_split(
    df: pd.DataFrame, train_end: pd.Timestamp, val_end: pd.Timestamp,
    *, test_end: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Các mốc cuối là biên loại trừ cho cả giờ phát và giờ đích xa nhất."""
    if train_end >= val_end or (test_end is not None and val_end >= test_end):
        raise ValueError("Các mốc chia phải tăng dần")
    validate_keys(df[KEYS].rename(columns={"issued_at": "time"}))
    ordered = df.sort_values(["issued_at", "station"])
    start = ordered.issued_at
    last = start + pd.Timedelta(hours=max(HORIZONS))
    train = ordered[last < train_end]
    validation = ordered[(start >= train_end) & (last < val_end)]
    in_test = start >= val_end
    if test_end is not None:
        in_test &= last < test_end
    return train, validation, ordered[in_test]


def _baseline_availability(predictions: pd.DataFrame) -> pd.DataFrame:
    """Một giờ cần đủ từng cặp mốc–chất, không đếm bù bằng dòng trùng."""
    rows = predictions.loc[
        predictions.model.isin(BASELINES)
        & predictions.horizon.isin(HORIZONS)
        & predictions.pollutant.isin(POLLUTANTS)
    ]
    if rows.duplicated([*FORECAST_KEYS, "model"]).any():
        raise ValueError("Trùng khóa dự báo baseline")
    available = rows.loc[np.isfinite(rows.y_pred)].groupby([*KEYS, "model"]).size()
    counts = available.unstack("model").reindex(columns=list(BASELINES))
    return counts.eq(len(TARGETS))


def _select_complete(
    raw: pd.DataFrame, part: pd.DataFrame, availability: pd.DataFrame, name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lọc các giờ có nhãn trong kỳ, mỗi giờ bị loại chỉ tính một lý do."""
    audit = pd.DataFrame(index=pd.Index(STATIONS.keys(), name="station"))
    audit["hours"] = raw.station.value_counts().reindex(audit.index, fill_value=0)
    audit["cross_boundary"] = audit.hours - part.station.value_counts().reindex(
        audit.index, fill_value=0
    )
    part = part.join(availability, on=KEYS, validate="one_to_one")
    checks = {
        "missing_inputs": part.ready.eq(True).fillna(False)
        & np.isfinite(part[FEATURE_COLUMNS]).all(axis=1),
        "missing_targets": np.isfinite(part[TARGETS]).all(axis=1),
        "missing_persistence": part[PERSISTENCE].eq(True),
        "missing_same_hour": part.same_hour.eq(True),
    }
    valid = pd.Series(True, index=part.index)
    for reason, passed in checks.items():
        removed = part.loc[valid & ~passed, "station"]
        audit[reason] = removed.value_counts().reindex(audit.index, fill_value=0)
        valid &= passed
    selected = part.loc[valid, [*KEYS, *FEATURE_COLUMNS, *TARGETS]]
    audit["kept"] = selected.station.value_counts().reindex(audit.index, fill_value=0)
    return selected.assign(split=name), audit.reset_index().assign(split=name)


def select_window(
    features: pd.DataFrame, predictions: pd.DataFrame, *,
    start: pd.Timestamp, stop: pd.Timestamp, name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Áp dụng tiêu chí mẫu chung cho một kỳ đánh giá độc lập [start, stop)."""
    if start >= stop:
        raise ValueError("Các mốc chia phải tăng dần")
    raw = features.loc[features.issued_at.between(start, stop, inclusive="left")]
    validate_keys(raw[KEYS].rename(columns={"issued_at": "time"}))
    last = raw.issued_at + pd.Timedelta(hours=max(HORIZONS))
    part = raw.loc[last < stop].sort_values(["issued_at", "station"], ignore_index=True)
    period = predictions.loc[predictions.issued_at.between(start, stop, inclusive="left")]
    selected, audit = _select_complete(raw, part, _baseline_availability(period), name)
    return selected.reset_index(drop=True), audit


def select_samples(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    *,
    periods: tuple[str, str, str, str] = PERIODS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Giữ cùng khóa; cho phép kiểm kê mốc khác mà không đổi mốc chính thức."""
    bounds = pd.DatetimeIndex(periods, tz=TIMEZONE)
    period = features.loc[
        features.issued_at.between(bounds[0], bounds[-1], inclusive="left")
    ].reset_index(drop=True)
    parts = time_split(period, bounds[1], bounds[2], test_end=bounds[3])
    availability = _baseline_availability(predictions)
    kept, reports = [], []
    for name, part, start, stop in zip(SPLITS, parts, bounds, bounds[1:]):
        raw = period.loc[period.issued_at.between(start, stop, inclusive="left")]
        selected, audit = _select_complete(raw, part, availability, name)
        kept.append(selected)
        reports.append(audit)
    return pd.concat(kept, ignore_index=True), pd.concat(reports, ignore_index=True)


def fit_scaler(train: pd.DataFrame) -> StandardScaler:
    """Chuẩn hóa từng cột của X hoặc ba nhãn cùng mốc trên Train."""
    if train.empty or not np.isfinite(train.to_numpy()).all():
        raise ValueError("Train trống hoặc chứa giá trị thiếu, vô hạn")
    return StandardScaler().set_output(transform="pandas").fit(train)


def _scaler_stats(train: pd.DataFrame) -> dict:
    scaler = fit_scaler(train)
    return {
        "columns": train.columns.tolist(), "n": len(train),
        "mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(),
        "scale": scaler.scale_.tolist(),
    }


def _restore_scaler(stats: dict, columns: list[str]) -> StandardScaler:
    """Đọc các thuộc tính đã học từ JSON để dùng transform và inverse_transform."""
    if stats["columns"] != columns:
        raise ValueError("Thứ tự cột bộ chuẩn hóa khác cấu hình hiện tại")
    scaler = StandardScaler().set_output(transform="pandas")
    scaler.feature_names_in_ = np.asarray(columns, dtype=object)
    scaler.n_features_in_ = len(columns)
    scaler.n_samples_seen_ = stats["n"]
    scaler.mean_ = np.asarray(stats["mean"])
    scaler.var_ = np.asarray(stats["var"])
    scaler.scale_ = np.asarray(stats["scale"])
    return scaler


def load_dataset(
    directory: Path = Path("data/processed"),
) -> tuple[pd.DataFrame, StandardScaler, dict[int, StandardScaler]]:
    """Đọc mẫu gốc, bộ chuẩn hóa X và ba bộ chuẩn hóa Y đã học trên Train."""
    samples = pd.read_parquet(directory / "samples.parquet")
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if (
        meta["boundaries"] != list(PERIODS) or meta["timezone"] != TIMEZONE
        or meta["counts"] != samples.split.value_counts().to_dict()
        or meta["horizons"] != list(HORIZONS) or meta["pollutants"] != list(POLLUTANTS)
        or samples.duplicated(KEYS).any()
    ):
        raise ValueError("Mốc chia hoặc số mẫu không khớp metadata.json")
    scalers = meta["scalers"]
    sx = _restore_scaler(scalers["X"], FEATURE_COLUMNS)
    sy = {h: _restore_scaler(scalers[f"Y_{h}h"], target_columns((h,))) for h in HORIZONS}
    return samples, sx, sy


def truth_table(samples: pd.DataFrame) -> pd.DataFrame:
    """Nhãn theo khóa dự báo để đánh giá ở đơn vị gốc, độc lập thứ tự dòng."""
    if samples.duplicated(KEYS).any():
        raise ValueError("Trùng khóa mẫu")
    parts = []
    for h in HORIZONS:
        columns = target_columns((h,))
        table = samples[[*KEYS, "split", *columns]].rename(columns=dict(zip(columns, POLLUTANTS)))
        parts.append(table.melt(
            id_vars=[*KEYS, "split"], var_name="pollutant", value_name="y_true",
        ).assign(horizon=h))
    return pd.concat(parts, ignore_index=True)[[*FORECAST_KEYS, "split", "y_true"]]


def run(root: Path) -> None:
    processed = root / "data" / "processed"
    samples, audit = select_samples(
        pd.read_parquet(processed / "features.parquet"),
        pd.read_parquet(processed / "baselines.parquet", columns=[*FORECAST_KEYS, "model", "y_pred"]),
    )
    if audit.loc[audit.split.eq("test"), "kept"].eq(0).any():
        raise ValueError("Có trạm không còn mẫu Test, cần kiểm tra độ phủ")
    if set(samples.split) != set(SPLITS):
        raise ValueError("Có tập trống sau khi lọc")
    train = samples.loc[samples.split.eq("train")]
    metadata = {
        "timezone": TIMEZONE, "boundaries": PERIODS, "keys": KEYS,
        "horizons": HORIZONS, "pollutants": list(POLLUTANTS),
        "counts": {name: int(samples.split.eq(name).sum()) for name in SPLITS},
        "scalers": {
            "X": _scaler_stats(train[FEATURE_COLUMNS]),
            **{f"Y_{h}h": _scaler_stats(train[target_columns((h,))]) for h in HORIZONS},
        },
    }
    samples.to_parquet(processed / "samples.parquet", index=False)
    (processed / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    audit.to_csv(reports / "split_counts.csv", index=False)
    print(metadata["counts"])


if __name__ == "__main__":
    run(Path.cwd())
