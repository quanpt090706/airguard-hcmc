"""Cây quyết định, Random Forest và dự báo thử tay. Phụ trách: thành viên 2."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from airguard.config import HORIZONS, INTERVAL_LEVEL, POLLUTANTS
from airguard.data.load import TIMEZONE
from airguard.features.build import FEATURE_COLUMNS
from airguard.features.split import load_dataset

RANDOM_STATE = 42
WHAT_IF_CONDITIONS = frozenset(
    ("pm25", "wind_speed", "rain", "temperature", "humidity")
)


def _validate_xy(X_train: pd.DataFrame, y_train: pd.DataFrame | pd.Series) -> None:
    """Tránh ghép nhầm nhãn với giờ phát khi các bảng có cùng số dòng."""
    if X_train.empty or not X_train.index.equals(y_train.index):
        raise ValueError("X và Y phải có cùng chỉ mục mẫu Train, đúng thứ tự")


def fit_tree_multi(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    params: Mapping[str, object] | None = None,
) -> DecisionTreeRegressor:
    """Huấn luyện một cây dự báo ba chất trên đúng các dòng Train được truyền vào."""
    _validate_xy(X_train, Y_train)
    options = {"random_state": RANDOM_STATE, **(params or {})}
    return DecisionTreeRegressor(**options).fit(X_train, Y_train)


def fit_rf_multi(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    params: Mapping[str, object] | None = None,
) -> RandomForestRegressor:
    """Huấn luyện một Random Forest đa nhiệm cho một mốc dự báo."""
    _validate_xy(X_train, Y_train)
    options = {"random_state": RANDOM_STATE, "n_jobs": -1, **(params or {})}
    return RandomForestRegressor(**options).fit(X_train, Y_train)


def fit_rf_single(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    pollutant: str,
    params: Mapping[str, object] | None = None,
) -> RandomForestRegressor:
    """Huấn luyện một RF cho một chất, dùng nguyên tập X của RF đa nhiệm."""
    if pollutant not in POLLUTANTS:
        raise ValueError(f"Chất ô nhiễm không hợp lệ: {pollutant}")
    _validate_xy(X_train, y_train)
    options = {"random_state": RANDOM_STATE, "n_jobs": -1, **(params or {})}
    return RandomForestRegressor(**options).fit(X_train, y_train)


def rf_interval_width(errors: pd.Series, level: float = INTERVAL_LEVEL) -> float:
    """Phân vị conformal của sai số tuyệt đối Validation, chưa dùng Test."""
    values = np.asarray(errors, dtype=float)
    if not 0 < level < 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Cần sai số Validation hữu hạn và mức khoảng trong (0, 1)")
    rank = min(int(np.ceil((values.size + 1) * level)), values.size)
    return float(np.partition(np.abs(values), rank - 1)[rank - 1])


def model_path(
    root: Path, model: str, horizon: int, pollutant: str | None = None
) -> Path:
    """Đặt tên model nhất quán giữa huấn luyện và giao diện."""
    if model not in {"tree_multi", "rf_multi", "rf_single"} or horizon not in HORIZONS:
        raise ValueError("Model hoặc mốc dự báo không hợp lệ")
    if (model == "rf_single") != (pollutant is not None):
        raise ValueError("RF đơn nhiệm cần tên chất; model đa nhiệm không cần")
    if pollutant is not None and pollutant not in POLLUTANTS:
        raise ValueError(f"Chất ô nhiễm không hợp lệ: {pollutant}")
    suffix = f"_{pollutant}" if pollutant is not None else ""
    return root / "models" / f"{model}_{horizon}h{suffix}.joblib"


def predict_what_if(
    model: RandomForestRegressor,
    row: pd.DataFrame,
    scaler_y: StandardScaler,
    conditions: Mapping[str, float],
) -> pd.DataFrame:
    """Dự báo gốc và giả định; đổi giá trị hiện tại và các trung bình chứa nó."""
    changed = _changed_row(row, conditions)
    original = np.asarray(model.predict(row)).reshape(1, -1)
    scenario = np.asarray(model.predict(changed)).reshape(1, -1)
    if original.shape[1] != len(POLLUTANTS) or scenario.shape[1] != len(POLLUTANTS):
        raise ValueError("What-if cần Random Forest đa nhiệm với ba đầu ra")
    base = np.asarray(scaler_y.inverse_transform(original))[0]
    value = np.asarray(scaler_y.inverse_transform(scenario))[0]
    return pd.DataFrame({"pollutant": list(POLLUTANTS), "base": base, "value": value})


def _changed_row(row: pd.DataFrame, conditions: Mapping[str, float]) -> pd.DataFrame:
    """Áp dụng đúng các thay đổi mà dữ liệu đầu vào lúc phát sẽ có."""
    if len(row) != 1 or list(row.columns) != FEATURE_COLUMNS:
        raise ValueError("Cần đúng một dòng với 63 đặc trưng theo thứ tự chung")
    if set(conditions) - WHAT_IF_CONDITIONS:
        raise ValueError("Điều kiện thử tay không hợp lệ")
    changed = row.copy()
    for name, value in conditions.items():
        if not np.isfinite(value):
            raise ValueError("Điều kiện thử tay phải là số hữu hạn")
        delta = float(value) - float(row.iloc[0][name])
        changed.loc[:, name] = float(value)
        for hours in (3, 6, 24):
            column = f"{name}_mean_{hours}h"
            changed.loc[:, column] = float(row.iloc[0][column]) + delta / hours
    return changed


def _test_row(
    samples: pd.DataFrame, station: int, issued_at: pd.Timestamp
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Chọn đúng một mẫu dự báo Test và chuẩn hóa giờ TP.HCM."""
    time = pd.Timestamp(issued_at)
    time = (
        time.tz_localize(TIMEZONE) if time.tzinfo is None else time.tz_convert(TIMEZONE)
    )
    selected = samples.loc[
        samples.split.eq("test")
        & samples.station.eq(station)
        & samples.issued_at.eq(time),
        FEATURE_COLUMNS,
    ]
    if len(selected) != 1:
        raise ValueError("Không tìm thấy đúng một mẫu Test cho trạm và giờ đã chọn")
    return selected, time


def _forest_value(
    model: RandomForestRegressor,
    row: pd.DataFrame,
    scaler_y: StandardScaler,
    pollutant_index: int,
    forest: str,
) -> float:
    """Đổi một đầu ra RF chung hoặc riêng về đơn vị nồng độ gốc."""
    predicted = np.asarray(model.predict(row)).reshape(-1)
    if forest == "rf_multi":
        original = np.asarray(
            scaler_y.inverse_transform(predicted.reshape(1, -1))
        ).reshape(-1)
        return float(original[pollutant_index])
    return float(
        predicted[0] * scaler_y.scale_[pollutant_index]
        + scaler_y.mean_[pollutant_index]
    )


def what_if_at(
    station: int,
    issued_at: pd.Timestamp,
    horizon: int,
    conditions: Mapping[str, float],
    root: Path | None = None,
) -> pd.DataFrame:
    """Adapter cho app: nạp mẫu Test, scaler Train và RF đa nhiệm đã lưu."""
    if horizon not in HORIZONS:
        raise ValueError("Mốc dự báo không hợp lệ")
    root = Path.cwd() if root is None else root
    samples, _, scalers_y = load_dataset(root / "data" / "processed")
    selected, _ = _test_row(samples, station, issued_at)
    model = joblib.load(model_path(root, "rf_multi", horizon))
    return predict_what_if(model, selected, scalers_y[horizon], conditions)


def what_if_blend_at(
    station: int,
    issued_at: pd.Timestamp,
    horizon: int,
    conditions: Mapping[str, float],
    root: Path | None = None,
) -> pd.DataFrame:
    """What-if khớp với rf_blend, kể cả baseline Persistence thay đổi."""
    if horizon not in HORIZONS:
        raise ValueError("Mốc dự báo không hợp lệ")
    root = Path.cwd() if root is None else root
    samples, _, scalers_y = load_dataset(root / "data" / "processed")
    selected, time = _test_row(samples, station, issued_at)
    changed = _changed_row(selected, conditions)
    manifest = json.loads(
        (root / "models" / "tree_manifest.json").read_text(encoding="utf-8")
    )
    choices = {
        (item["horizon"], item["pollutant"]): item
        for item in manifest["blend_selection"]
    }
    baseline = pd.read_parquet(
        root / "data" / "processed" / "baselines.parquet",
        columns=["station", "issued_at", "horizon", "pollutant", "model", "y_pred"],
    )
    result = []
    for index, pollutant in enumerate(POLLUTANTS):
        choice = choices[horizon, pollutant]
        forest = choice["forest"]
        model = joblib.load(
            model_path(
                root, forest, horizon, pollutant if forest == "rf_single" else None
            )
        )

        found = baseline.loc[
            baseline.station.eq(station)
            & baseline.issued_at.eq(time)
            & baseline.horizon.eq(horizon)
            & baseline.pollutant.eq(pollutant)
            & baseline.model.eq(choice["baseline"]),
            "y_pred",
        ]
        if len(found) != 1 or not np.isfinite(found.iloc[0]):
            raise ValueError("Không tìm thấy đúng một baseline cho dự báo kết hợp")
        base_baseline = float(found.iloc[0])
        changed_baseline = base_baseline
        if choice["baseline"] == "persistence" and pollutant in conditions:
            changed_baseline = float(conditions[pollutant])
        weight = float(choice["forest_weight"])
        result.append(
            {
                "pollutant": pollutant,
                "base": weight
                * _forest_value(model, selected, scalers_y[horizon], index, forest)
                + (1 - weight) * base_baseline,
                "value": weight
                * _forest_value(model, changed, scalers_y[horizon], index, forest)
                + (1 - weight) * changed_baseline,
            }
        )
    return pd.DataFrame(result)
