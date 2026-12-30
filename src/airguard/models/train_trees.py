"""Chọn cấu hình trên Validation, huấn luyện model cây và xuất kết quả bàn giao."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from airguard.config import ALL_STATIONS, HORIZONS, INTERVAL_LEVEL, POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.features.split import load_dataset, truth_table
from airguard.models.baselines import FORECAST_KEYS
from airguard.models.trees import (
    RANDOM_STATE,
    fit_rf_multi,
    fit_rf_single,
    fit_tree_multi,
    model_path,
    rf_interval_width,
)

# Hai vòng: thử rộng bằng rừng nhỏ, rồi so hai cấu hình tốt nhất bằng rừng cuối.
# Mọi điểm chọn cấu hình đều lấy trên Validation; Test chỉ được đọc ở bước xuất kết quả.
RF_SCREEN_TREES = 96
RF_FINAL_TREES = 320
RF_CANDIDATES = (
    {"max_depth": 8, "min_samples_leaf": 2, "max_features": 0.7},
    {"max_depth": 12, "min_samples_leaf": 2, "max_features": 0.7},
    {"max_depth": None, "min_samples_leaf": 2, "max_features": 0.7},
    {"max_depth": 12, "min_samples_leaf": 5, "max_features": 0.7},
    {"max_depth": None, "min_samples_leaf": 5, "max_features": 0.7},
    {"max_depth": 12, "min_samples_leaf": 2, "max_features": 1.0},
    {"max_depth": None, "min_samples_leaf": 2, "max_features": 1.0},
    {"max_depth": None, "min_samples_leaf": 10, "max_features": 0.7},
)
TREE_CANDIDATES = tuple(
    {"max_depth": depth, "min_samples_leaf": leaf}
    for depth in (6, 10, 16, None)
    for leaf in (5, 15)
)
TreeModel = DecisionTreeRegressor | RandomForestRegressor


def _fit(
    kind: str,
    X: pd.DataFrame,
    Y: pd.DataFrame | pd.Series,
    pollutant: str | None,
    params: dict[str, object],
) -> TreeModel:
    if kind == "tree_multi":
        return fit_tree_multi(X, Y, params)
    if kind == "rf_multi":
        return fit_rf_multi(X, Y, params)
    if kind == "rf_single" and pollutant is not None:
        return fit_rf_single(X, Y, pollutant, params)
    raise ValueError("Loại model không hợp lệ")


def _trial(
    kind: str,
    horizon: int,
    pollutant: str | None,
    stage: str,
    params: dict[str, object],
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame | pd.Series,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame | pd.Series,
) -> tuple[TreeModel, dict]:
    started = perf_counter()
    fitted = _fit(kind, X_train, Y_train, pollutant, params)
    seconds = perf_counter() - started
    predicted = np.asarray(fitted.predict(X_val))
    actual = np.asarray(Y_val)
    score = float(np.abs(actual - predicted).mean())
    return fitted, {
        "model": kind,
        "horizon": horizon,
        "pollutant": pollutant or "all",
        "stage": stage,
        "params": json.dumps(params, sort_keys=True),
        "val_mae_scaled": score,
        "fit_seconds": seconds,
    }


def tune_model(
    kind: str,
    horizon: int,
    pollutant: str | None,
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame | pd.Series,
    X_val: pd.DataFrame,
    Y_val: pd.DataFrame | pd.Series,
) -> tuple[TreeModel, dict[str, object], list[dict]]:
    """Chọn theo MAE chuẩn hóa; mỗi chất có trọng số ngang nhau ở model đa nhiệm."""
    trials: list[dict] = []
    if kind == "tree_multi":
        candidates = list(TREE_CANDIDATES)
        best = None
        for config in candidates:
            fitted, record = _trial(
                kind,
                horizon,
                pollutant,
                "final",
                config,
                X_train,
                Y_train,
                X_val,
                Y_val,
            )
            trials.append(record)
            if best is None or record["val_mae_scaled"] < best[1]["val_mae_scaled"]:
                best = (fitted, record, config)
        assert best is not None
        return best[0], best[2], trials

    screened = []
    for config in RF_CANDIDATES:
        params = {"n_estimators": RF_SCREEN_TREES, **config}
        _, record = _trial(
            kind, horizon, pollutant, "screen", params, X_train, Y_train, X_val, Y_val
        )
        trials.append(record)
        screened.append((record["val_mae_scaled"], config))
    best = None
    for _, config in sorted(screened, key=lambda item: item[0])[:2]:
        params = {"n_estimators": RF_FINAL_TREES, **config}
        fitted, record = _trial(
            kind, horizon, pollutant, "final", params, X_train, Y_train, X_val, Y_val
        )
        trials.append(record)
        if best is None or record["val_mae_scaled"] < best[1]["val_mae_scaled"]:
            best = (fitted, record, params)
    assert best is not None
    return best[0], best[2], trials


def _predict_raw(
    model: TreeModel, X: pd.DataFrame, scaler: StandardScaler, pollutant: str | None
) -> np.ndarray:
    scaled = np.asarray(model.predict(X))
    if pollutant is None:
        return np.asarray(scaler.inverse_transform(scaled.reshape(-1, len(POLLUTANTS))))
    index = list(POLLUTANTS).index(pollutant)
    return scaled * scaler.scale_[index] + scaler.mean_[index]


def _prediction_rows(
    samples: pd.DataFrame,
    horizon: int,
    model_name: str,
    pollutant: str | None,
    prediction: np.ndarray,
) -> pd.DataFrame:
    """Một dòng cho mỗi khóa dự báo, luôn giữ thứ tự mẫu đầu vào."""
    matrix = prediction.reshape(-1, 1) if pollutant else prediction
    names = [pollutant] if pollutant else list(POLLUTANTS)
    if matrix.shape != (len(samples), len(names)):
        raise ValueError("Số dự báo không khớp mẫu và chất")
    blocks = []
    for column, name in enumerate(names):
        blocks.append(
            pd.DataFrame(
                {
                    "station": samples.station.to_numpy(),
                    "issued_at": samples.issued_at.to_numpy(),
                    "horizon": horizon,
                    "pollutant": name,
                    "model": model_name,
                    "split": samples.split.to_numpy(),
                    "y_true": samples[f"y_{name}_{horizon}h"].to_numpy(),
                    "y_pred": matrix[:, column],
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)


def _scores(rows: pd.DataFrame) -> pd.DataFrame:
    """MAE/RMSE/R² theo tập, trạm, mốc và chất; dòng trạm 0 gộp sáu trạm."""
    all_stations = rows.assign(station=ALL_STATIONS)
    grouped = pd.concat([rows, all_stations], ignore_index=True).groupby(
        ["split", "station", "model", "horizon", "pollutant"], sort=True
    )
    result = []
    for key, part in grouped:
        truth, predicted = part.y_true.to_numpy(), part.y_pred.to_numpy()
        coverage = (
            float(((part.low <= part.y_true) & (part.y_true <= part.high)).mean())
            if part.model.iloc[0] == "rf_multi"
            else np.nan
        )
        result.append(
            {
                **dict(zip(("split", "station", "model", "horizon", "pollutant"), key)),
                "mae": mean_absolute_error(truth, predicted),
                "rmse": np.sqrt(mean_squared_error(truth, predicted)),
                "r2": r2_score(truth, predicted) if len(part) > 1 else np.nan,
                "coverage": coverage,
                "n": len(part),
            }
        )
    return pd.DataFrame(result)


def validate_predictions(
    frame: pd.DataFrame, partitions: dict[str, pd.DataFrame]
) -> None:
    """Mọi model phải dự báo đủ đúng cùng khóa ở mỗi tập, mốc và chất."""
    if frame.duplicated([*FORECAST_KEYS, "model", "split"]).any():
        raise ValueError("Dự báo trùng khóa")
    if not np.isfinite(frame[["y_true", "y_pred"]].to_numpy()).all():
        raise ValueError("Có dự báo hoặc nhãn không hữu hạn")
    groups = frame.groupby(["split", "model", "horizon", "pollutant"])
    for split in ("validation", "test"):
        expected_keys = pd.MultiIndex.from_frame(
            partitions[split][["station", "issued_at"]]
        )
        for model in (
            "tree_multi",
            "rf_multi",
            "rf_single",
            "persistence",
            "same_hour",
        ):
            for horizon in HORIZONS:
                for pollutant in POLLUTANTS:
                    key = (split, model, horizon, pollutant)
                    if key not in groups.groups or len(groups.get_group(key)) != len(
                        expected_keys
                    ):
                        raise ValueError(
                            f"Thiếu dự báo: {split}/{model}/{horizon}/{pollutant}"
                        )
                    actual_keys = pd.MultiIndex.from_frame(
                        groups.get_group(key)[["station", "issued_at"]]
                    )
                    if len(actual_keys.difference(expected_keys)) or len(
                        expected_keys.difference(actual_keys)
                    ):
                        raise ValueError(f"Khóa dự báo khác tập chung: {key}")
    rf = frame.loc[frame.model.eq("rf_multi")]
    if not (
        np.isfinite(rf[["low", "high"]].to_numpy()).all()
        and rf.low.le(rf.y_pred).all()
        and rf.y_pred.le(rf.high).all()
    ):
        raise ValueError("Khoảng dự báo RF không bao quanh giá trị dự báo")


def run(root: Path) -> None:
    """Huấn luyện trên Train, chọn trên Validation rồi đánh giá Test một lần."""
    processed, reports = root / "data" / "processed", root / "reports"
    samples, _, scalers_y = load_dataset(processed)
    partitions = {
        name: samples.loc[samples.split.eq(name)].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }
    train, validation = partitions["train"], partitions["validation"]
    if any(part.empty for part in partitions.values()):
        raise ValueError("Thiếu một tập dữ liệu")

    models: dict[tuple[str, int, str | None], TreeModel] = {}
    choices, trials, importances = [], [], []
    for horizon in HORIZONS:
        columns = target_columns((horizon,))
        scaler = scalers_y[horizon]
        Y_train = scaler.transform(train[columns])
        Y_val = scaler.transform(validation[columns])
        for kind, pollutant in [
            ("tree_multi", None),
            ("rf_multi", None),
            *(("rf_single", name) for name in POLLUTANTS),
        ]:
            label = f"{kind}/{horizon}h/{pollutant or 'all'}"
            y_train = (
                Y_train if pollutant is None else Y_train[f"y_{pollutant}_{horizon}h"]
            )
            y_val = Y_val if pollutant is None else Y_val[f"y_{pollutant}_{horizon}h"]
            fitted, params, tried = tune_model(
                kind,
                horizon,
                pollutant,
                train[FEATURE_COLUMNS],
                y_train,
                validation[FEATURE_COLUMNS],
                y_val,
            )
            models[kind, horizon, pollutant] = fitted
            choices.append(
                {
                    "model": kind,
                    "horizon": horizon,
                    "pollutant": pollutant or "all",
                    "params": params,
                    "val_mae_scaled": min(
                        row["val_mae_scaled"]
                        for row in tried
                        if row["stage"] == "final"
                    ),
                }
            )
            trials.extend(tried)
            for feature, importance in zip(
                FEATURE_COLUMNS, fitted.feature_importances_
            ):
                importances.append(
                    {
                        "model": kind,
                        "horizon": horizon,
                        "pollutant": pollutant or "all",
                        "feature": feature,
                        "importance": importance,
                    }
                )
            print(
                f"{label}: MAE Validation chuẩn hóa {choices[-1]['val_mae_scaled']:.4f}",
                flush=True,
            )

    # Khóa toàn bộ cấu hình trước khi đọc Test. Baseline cũng chỉ dùng các khóa chung.
    predictions = []
    for split in ("validation", "test"):
        part = partitions[split]
        X = part[FEATURE_COLUMNS]
        for (kind, horizon, pollutant), model in models.items():
            prediction = _predict_raw(model, X, scalers_y[horizon], pollutant)
            predictions.append(
                _prediction_rows(part, horizon, kind, pollutant, prediction)
            )
    baseline = pd.read_parquet(processed / "baselines.parquet")
    common = pd.concat(
        [
            part[["station", "issued_at", "split"]]
            for part in (validation, partitions["test"])
        ],
        ignore_index=True,
    )
    baseline = baseline.merge(
        common, on=["station", "issued_at"], how="inner", validate="many_to_one"
    )
    truth = truth_table(pd.concat([validation, partitions["test"]], ignore_index=True))
    baseline = baseline.merge(
        truth, on=[*FORECAST_KEYS, "split"], how="left", validate="many_to_one"
    )
    if baseline.y_true.isna().any() or baseline.y_pred.isna().any():
        raise ValueError("Baseline thiếu dự báo hoặc nhãn trên mẫu chung")
    predictions.append(baseline[[*FORECAST_KEYS, "model", "split", "y_true", "y_pred"]])
    frame = pd.concat(predictions, ignore_index=True)
    frame["low"], frame["high"] = np.nan, np.nan
    intervals = []
    for horizon in HORIZONS:
        for pollutant in POLLUTANTS:
            rf = (
                frame.model.eq("rf_multi")
                & frame.horizon.eq(horizon)
                & frame.pollutant.eq(pollutant)
            )
            val = rf & frame.split.eq("validation")
            width = rf_interval_width(
                frame.loc[val, "y_true"] - frame.loc[val, "y_pred"]
            )
            frame.loc[rf, "low"] = np.maximum(0, frame.loc[rf, "y_pred"] - width)
            frame.loc[rf, "high"] = frame.loc[rf, "y_pred"] + width
            intervals.append(
                {
                    "horizon": horizon,
                    "pollutant": pollutant,
                    "level": INTERVAL_LEVEL,
                    "width": width,
                    "n_calibration": int(val.sum()),
                }
            )
    validate_predictions(frame, partitions)

    root.joinpath("models").mkdir(exist_ok=True)
    reports.mkdir(exist_ok=True)
    for (kind, horizon, pollutant), fitted in models.items():
        joblib.dump(fitted, model_path(root, kind, horizon, pollutant))
    manifest = {
        "random_state": RANDOM_STATE,
        "scikit_learn": sklearn.__version__,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(partitions["test"]),
        "features": FEATURE_COLUMNS,
        "selection_metric": "mean absolute error on Train-scaled Validation targets",
        "search": {
            "rf_screen_trees": RF_SCREEN_TREES,
            "rf_final_trees": RF_FINAL_TREES,
            "rf_candidates": RF_CANDIDATES,
            "tree_candidates": TREE_CANDIDATES,
        },
        "selected": choices,
    }
    (root / "models" / "tree_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    frame.to_parquet(processed / "tree_predictions.parquet", index=False)
    pd.DataFrame(trials).to_csv(reports / "tree_tuning.csv", index=False)
    pd.DataFrame(importances).to_csv(
        reports / "tree_feature_importance.csv", index=False
    )
    pd.DataFrame(intervals).to_csv(reports / "tree_intervals.csv", index=False)
    scores = _scores(frame)
    scores.to_csv(reports / "tree_metrics.csv", index=False)
    print(
        scores.loc[
            (scores.split.eq("test")) & (scores.station.eq(ALL_STATIONS)),
            ["model", "horizon", "pollutant", "mae", "rmse", "r2", "coverage"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(Path.cwd())
