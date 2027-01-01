"""Tính các chặng minh họa một dự báo từ số đo đến kết quả cuối."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd

from airguard.config import HORIZONS, POLLUTANTS
from airguard.data.clean import INPUTS
from airguard.data.load import TIMEZONE
from airguard.features.build import FEATURE_COLUMNS
from airguard.features.split import load_dataset
from airguard.models.linear import predict_concentration, regression_path
from airguard.models.linear_baseline import predict_linear
from airguard.models.trees import _changed_row, model_path

TREE_MODELS = ("tree_multi", "rf_multi", "rf_single")
REGRESSION_MODELS = ("ridge", "lasso", "svr")


@lru_cache(maxsize=16)
def read_table(path: str) -> pd.DataFrame:
    """Cache parquet để giao diện không đọc lại bảng ở mỗi thao tác."""
    return pd.read_parquet(path)


@lru_cache(maxsize=32)
def load_model(path: str):
    """Cache model đã nạp vì mỗi thao tác what-if cần dự báo lại."""
    return joblib.load(path)


@lru_cache(maxsize=8)
def _read_json(path: str) -> dict:
    """Cache manifest blend dùng chung cho các lần tính."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _read_csv(path: str) -> pd.DataFrame:
    """Cache bảng độ rộng khoảng để tránh đọc lặp."""
    return pd.read_csv(path)


@lru_cache(maxsize=8)
def _dataset(directory: str):
    """Cache mẫu cùng scaler; loader đã kiểm tra số mẫu theo metadata."""
    return load_dataset(Path(directory))


def local_time(issued_at: pd.Timestamp) -> pd.Timestamp:
    """Đổi giờ đầu vào về múi giờ TP.HCM để khớp dữ liệu."""
    time = pd.Timestamp(issued_at)
    return time.tz_localize(TIMEZONE) if time.tzinfo is None else time.tz_convert(TIMEZONE)


def _processed(root: Path, name: str) -> pd.DataFrame:
    return read_table(str(Path(root) / "data" / "processed" / name))


def find_sample(root: Path, station: int, issued_at: pd.Timestamp) -> pd.Series:
    """Tìm đúng một mẫu Test theo trạm và giờ phát."""
    samples, _, _ = _dataset(str(Path(root) / "data" / "processed"))
    time = local_time(issued_at)
    found = samples.loc[
        samples.split.eq("test") & samples.station.eq(station) & samples.issued_at.eq(time)
    ]
    if len(found) != 1:
        raise ValueError("Không tìm thấy đúng một mẫu Test cho trạm và giờ đã chọn")
    return found.iloc[0]


def raw_day(root: Path, station: int, issued_at: pd.Timestamp) -> pd.DataFrame:
    """Chặng 1: lấy 24 giờ số đo gốc, gồm giờ phát và 23 giờ trước đó."""
    stop = local_time(issued_at)
    start = stop - pd.Timedelta(hours=23)
    rows = _processed(root, "observations.parquet")
    return rows.loc[rows.station.eq(station) & rows.time.between(start, stop)].copy()


def cleaned_day(root: Path, station: int, issued_at: pd.Timestamp) -> pd.DataFrame:
    """Chặng 2: thay giờ đã xác nhận nghi lỗi bằng giá trị sạch từ đầu vào kế tiếp."""
    raw = raw_day(root, station, issued_at)
    inputs = _processed(root, "inputs.parquet")
    selected = inputs.loc[inputs.station.eq(station) & inputs.time.isin(raw.time)]
    result = selected[["station", "time", *INPUTS]].copy().reset_index(drop=True)
    history = selected[[f"previous_{name}" for name in INPUTS]].reset_index(drop=True)
    # Cờ giờ s chỉ được biết ở s+1, nên giờ phát vẫn giữ số đo hiện tại.
    if len(result) > 1:
        result.iloc[:-1, result.columns.get_indexer(INPUTS)] = history.iloc[1:].to_numpy()
    return result


def feature_rows(
    root: Path, station: int, issued_at: pd.Timestamp, conditions: Mapping[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chặng 3: lấy đặc trưng Test và tạo dòng theo điều kiện giả định."""
    sample = find_sample(root, station, issued_at)
    base = sample.loc[list(FEATURE_COLUMNS)].to_frame().T
    return base, _changed_row(base, conditions)


def scaled_rows(
    root: Path, base: pd.DataFrame, changed: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chặng 4: chuẩn hóa hai dòng bằng scaler X chỉ fit trên Train."""
    _, scaler_x, _ = _dataset(str(Path(root) / "data" / "processed"))
    return scaler_x.transform(base), scaler_x.transform(changed)


def load_models(root: Path, name: str, horizon: int) -> list:
    """Nạp một model đa đầu ra hoặc ba model một đầu ra theo tên."""
    find_path = regression_path if name in REGRESSION_MODELS else model_path
    # rf_single và svr học riêng từng chất nên có ba file, các model khác có một.
    parts = list(POLLUTANTS) if name in ("rf_single", "svr") else [None]
    paths = [find_path(root, name, horizon, pollutant) for pollutant in parts]
    return [load_model(str(path)) for path in paths]


def _baseline_value(root, station, time, horizon, pollutant, name):
    baseline = _processed(root, "baselines.parquet")
    rows = baseline.loc[
        baseline.station.eq(station) & baseline.issued_at.eq(time)
        & baseline.horizon.eq(horizon) & baseline.pollutant.eq(pollutant)
        & baseline.model.eq(name), "y_pred",
    ]
    if len(rows) != 1 or not np.isfinite(rows.iloc[0]):
        raise ValueError(f"Thiếu baseline {name} cho {pollutant}")
    return float(rows.iloc[0])


def baseline_guesses(root, station, time, horizon, conditions) -> pd.DataFrame:
    """Lấy dự báo baseline gốc và cập nhật persistence theo điều kiện."""
    rows = []
    for pollutant in POLLUTANTS:
        for name in ("persistence", "same_hour"):
            base = _baseline_value(root, station, time, horizon, pollutant, name)
            same_hour_uses_issue = name == "same_hour" and horizon == 24
            # Ở +24 giờ, giờ nguồn của same_hour chính là giờ phát.
            follows_condition = name == "persistence" or same_hour_uses_issue
            value = float(conditions[pollutant]) if follows_condition and pollutant in conditions else base
            rows.append({"model": name, "pollutant": pollutant, "base": base, "value": value})
    return pd.DataFrame(rows, columns=["model", "pollutant", "base", "value"])


def model_guesses(
    root: Path, station: int, issued_at: pd.Timestamp, horizon: int,
    base: pd.DataFrame, changed: pd.DataFrame, conditions: Mapping[str, float],
) -> pd.DataFrame:
    """Chặng 5: dự báo một lần cho mỗi model rồi ghép kết quả baseline."""
    if horizon not in HORIZONS:
        raise ValueError("Mốc dự báo không hợp lệ")
    _, _, scalers_y = _dataset(str(Path(root) / "data" / "processed"))
    # Hàng 0 là điều kiện gốc, hàng 1 là giả định. Cây dùng số gốc, hồi quy dùng số chuẩn hóa.
    original = pd.concat([base, changed])
    scaled = pd.concat(scaled_rows(root, base, changed))
    rows = []
    for name in (*TREE_MODELS, *REGRESSION_MODELS):
        X = scaled if name in REGRESSION_MODELS else original
        values = predict_concentration(load_models(Path(root), name, horizon), X, scalers_y[horizon])
        for index, pollutant in enumerate(POLLUTANTS):
            rows.append({"model": name, "pollutant": pollutant,
                         "base": float(values[0, index]), "value": float(values[1, index])})
    linear_path = Path(root) / "models" / "linear.json"
    bundle = _read_json(str(linear_path))
    linear = predict_linear(original.astype(float), bundle)
    columns = [f"y_{p}_{horizon}h" for p in POLLUTANTS]
    linear_values = np.maximum(linear[columns].to_numpy(dtype=float), 0)
    for index, pollutant in enumerate(POLLUTANTS):
        rows.append({"model": "linear", "pollutant": pollutant,
                     "base": float(linear_values[0, index]), "value": float(linear_values[1, index])})
    baselines = baseline_guesses(root, station, local_time(issued_at), horizon, conditions)
    return pd.concat([pd.DataFrame(rows), baselines], ignore_index=True)


def final_result(
    root: Path, station: int, issued_at: pd.Timestamp, horizon: int, guesses: pd.DataFrame
) -> pd.DataFrame:
    """Chặng 6: trộn model, thêm khoảng hiệu chỉnh và nhãn Test."""
    manifest = _read_json(str(Path(root) / "models" / "tree_manifest.json"))
    choices = pd.DataFrame(manifest["blend_selection"]).set_index(["horizon", "pollutant"])
    lookup = guesses.set_index(["model", "pollutant"])
    widths = _read_csv(str(Path(root) / "reports" / "intervals.csv"))
    widths = widths.loc[widths.model.eq("rf_blend") & widths.horizon.eq(horizon)].set_index("pollutant")
    sample = find_sample(root, station, issued_at)
    rows = []
    for pollutant in POLLUTANTS:
        choice = choices.loc[(horizon, pollutant)]
        forest = lookup.loc[(choice.forest, pollutant)]
        baseline = lookup.loc[(choice.baseline, pollutant)]
        weight = float(choice.forest_weight)
        base = weight * forest.base + (1 - weight) * baseline.base
        value = weight * forest.value + (1 - weight) * baseline.value
        width = float(widths.loc[pollutant, "width"])
        rows.append({"pollutant": pollutant, "forest": choice.forest, "baseline": choice.baseline,
                     "forest_weight": weight, "base": base, "value": value,
                     "low": max(value - width, 0), "high": value + width,
                     "y_true": sample[f"y_{pollutant}_{horizon}h"]})
    return pd.DataFrame(rows)


def find_fault_example(root: Path) -> tuple[int, pd.Timestamp] | None:
    """Tìm mẫu đầu tiên hiển thị một phép sửa có cờ lỗi thật."""
    observations = _processed(root, "observations.parquet")
    faults = observations.loc[observations.anomaly.fillna("").ne("")].sort_values("time")
    samples, _, _ = _dataset(str(Path(root) / "data" / "processed"))
    tests = samples.loc[samples.split.eq("test"), ["station", "issued_at"]]
    for fault in faults.itertuples(index=False):
        pollutant = fault.anomaly
        if pollutant not in POLLUTANTS or not np.isfinite(getattr(fault, pollutant)):
            continue
        later = tests.loc[
            tests.station.eq(fault.station)
            & tests.issued_at.ge(fault.time + pd.Timedelta(hours=1))
            & tests.issued_at.le(fault.time + pd.Timedelta(hours=23))
        ].sort_values("issued_at")
        for sample in later.itertuples(index=False):
            raw = raw_day(root, int(fault.station), sample.issued_at)
            clean = cleaned_day(root, int(fault.station), sample.issued_at)
            raw_value = raw.loc[raw.time.eq(fault.time), pollutant]
            clean_value = clean.loc[clean.time.eq(fault.time), pollutant]
            if len(raw_value) == 1 and len(clean_value) == 1:
                fixed = clean_value.iloc[0]
                if np.isfinite(fixed) and raw_value.iloc[0] != fixed:
                    return int(fault.station), sample.issued_at
    return None
