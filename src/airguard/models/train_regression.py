"""Huấn luyện hồi quy, chọn cấu hình và lưu dự báo."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from airguard.config import HORIZONS, POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.features.split import load_dataset
from airguard.models.linear import (
    LASSO_CANDIDATES,
    RIDGE_CANDIDATES,
    SVR_CANDIDATES,
    fit_lasso,
    fit_ridge,
    fit_svr,
    predict_concentration,
    regression_path,
)
from airguard.models.train_trees import BLEND_SELECTION_END

EXPECTED_COUNTS = {"train": 4517, "validation": 2676, "test": 3609}
MODEL_NAMES = ("ridge", "lasso", "svr")


def check_samples(samples: pd.DataFrame) -> None:
    """Dừng sớm để mọi mô hình dùng đúng bộ chia chung."""
    counts = samples.split.value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Số mẫu không khớp: {counts}")


def split_samples(samples: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tách Train, nửa đầu Validation để chọn và phần cần dự báo."""
    train = samples.loc[samples.split.eq("train")]
    validation = samples.loc[samples.split.eq("validation")]
    # Nửa đầu Validation tránh dùng nhãn chạm hoặc vượt mốc chọn tham số.
    early_end = validation.issued_at + pd.Timedelta(hours=max(HORIZONS))
    selection = validation.loc[early_end < BLEND_SELECTION_END]
    future = samples.loc[samples.split.isin(("validation", "test"))]
    if len(selection) != 1151:
        raise ValueError(f"Cần 1151 mẫu chọn tham số, có {len(selection)}")
    late = validation.loc[validation.issued_at >= BLEND_SELECTION_END]
    if len(late) != 1384:
        raise ValueError(f"Cần 1384 mẫu hiệu chỉnh khoảng, có {len(late)}")
    return train, selection, future


def append_trials(rows: list, name: str, horizon: int, pollutant: str, trials: list) -> None:
    """Ghi lịch sử thử và chỉ đánh dấu cấu hình thắng đầu tiên khi hòa điểm."""
    best_score = min(trial["val_mae_scaled"] for trial in trials)
    chosen = next(i for i, trial in enumerate(trials) if trial["val_mae_scaled"] == best_score)
    for index, trial in enumerate(trials):
        rows.append({
            "model": name,
            "horizon": horizon,
            "pollutant": pollutant,
            "params": json.dumps(trial["params"], sort_keys=True),
            "val_mae_scaled": trial["val_mae_scaled"],
            "fit_seconds": trial["fit_seconds"],
            "selected": index == chosen,
        })


def prediction_rows(samples: pd.DataFrame, horizon: int, name: str, values: np.ndarray) -> pd.DataFrame:
    """Tạo bảng dài có một dự báo cho mỗi mẫu và chất."""
    parts = []
    for index, pollutant in enumerate(POLLUTANTS):
        parts.append(pd.DataFrame({
            "station": samples.station.to_numpy(),
            "issued_at": samples.issued_at.to_numpy(),
            "horizon": horizon,
            "pollutant": pollutant,
            "model": name,
            "split": samples.split.to_numpy(),
            "y_true": samples[f"y_{pollutant}_{horizon}h"].to_numpy(),
            "y_pred": values[:, index],
        }))
    return pd.concat(parts, ignore_index=True)


def check_predictions(predictions: pd.DataFrame) -> None:
    """Kiểm tra số dòng riêng từng model, khóa và giá trị trước khi lưu."""
    for name in MODEL_NAMES:
        for split, count in (("validation", 2676), ("test", 3609)):
            expected = count * len(HORIZONS) * len(POLLUTANTS)
            actual = len(predictions.loc[predictions.model.eq(name) & predictions.split.eq(split)])
            if actual != expected:
                raise ValueError(f"Số dòng dự báo {split} của model {name} không đúng: {actual}")
    keys = ["station", "issued_at", "horizon", "pollutant", "model", "split"]
    values = predictions[["y_true", "y_pred"]].to_numpy()
    if predictions.duplicated(keys).any() or not np.isfinite(values).all():
        raise ValueError("Dự báo bị trùng khóa hoặc có giá trị không hữu hạn")


def train_ridge_or_lasso(name: str, X_train, Y_train, X_selection, Y_selection):
    """Fit một mô hình đa đầu ra bằng cấu hình ứng với tên model."""
    fitter, candidates = (fit_ridge, RIDGE_CANDIDATES) if name == "ridge" else (fit_lasso, LASSO_CANDIDATES)
    return fitter(X_train, Y_train, X_selection, Y_selection, candidates)


def train_svr(X_train, Y_train, X_selection, Y_selection):
    """Fit ba SVR độc lập vì mỗi SVR dự báo một chất."""
    jobs = [
        delayed(fit_svr)(
            X_train, Y_train[f"y_{pollutant}"], X_selection,
            Y_selection[f"y_{pollutant}"], SVR_CANDIDATES,
        )
        for pollutant in POLLUTANTS
    ]
    return Parallel(n_jobs=3)(jobs)


def fit_horizon(root: Path, horizon: int, train: pd.DataFrame, selection: pd.DataFrame,
                future: pd.DataFrame, scaled: dict) -> tuple[list, pd.DataFrame]:
    """Fit mọi model ở một mốc, lưu model và trả báo cáo cùng dự báo."""
    columns = target_columns((horizon,))
    scaler_y = scaled["scalers_y"][horizon]
    Y_train = scaler_y.transform(train[columns])
    Y_selection = scaler_y.transform(selection[columns])
    reports, predictions = [], []
    for name in MODEL_NAMES:
        if name == "svr":
            train_y = Y_train.set_axis([f"y_{p}" for p in POLLUTANTS], axis=1)
            selection_y = Y_selection.set_axis([f"y_{p}" for p in POLLUTANTS], axis=1)
            fitted = train_svr(scaled["X_train"], train_y, scaled["X_selection"], selection_y)
            models = [item[0] for item in fitted]
            for pollutant, (model, trials) in zip(POLLUTANTS, fitted):
                append_trials(reports, name, horizon, pollutant, trials)
                joblib.dump(model, regression_path(root, name, horizon, pollutant))
        else:
            model, trials = train_ridge_or_lasso(
                name, scaled["X_train"], Y_train, scaled["X_selection"], Y_selection
            )
            models = [model]
            append_trials(reports, name, horizon, "all", trials)
            joblib.dump(model, regression_path(root, name, horizon))
        values = predict_concentration(models, scaled["X_future"], scaler_y)
        predictions.append(prediction_rows(future, horizon, name, values))
    return reports, pd.concat(predictions, ignore_index=True)


def run(root: Path) -> None:
    """Đọc dữ liệu, fit theo mốc, kiểm tra rồi lưu model và dự báo."""
    processed = root / "data" / "processed"
    samples, scaler_x, scalers_y = load_dataset(processed)
    check_samples(samples)
    train, selection, future = split_samples(samples)
    scaled = {
        "X_train": scaler_x.transform(train[FEATURE_COLUMNS]),
        "X_selection": scaler_x.transform(selection[FEATURE_COLUMNS]),
        "X_future": scaler_x.transform(future[FEATURE_COLUMNS]),
        "scalers_y": scalers_y,
    }
    report_rows, prediction_parts = [], []
    (root / "models").mkdir(exist_ok=True)
    for horizon in HORIZONS:
        reports, predictions = fit_horizon(root, horizon, train, selection, future, scaled)
        report_rows.extend(reports)
        prediction_parts.append(predictions)

    output = pd.concat(prediction_parts, ignore_index=True)
    check_predictions(output)
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    tuning = pd.DataFrame(report_rows)
    tuning.to_csv(reports / "regression_tuning.csv", index=False)
    output.to_parquet(processed / "regression_predictions.parquet", index=False)
    for row in tuning.loc[tuning.selected].itertuples():
        print(f"{row.model} {row.horizon}h {row.pollutant}: {row.params}")


if __name__ == "__main__":
    run(Path.cwd())
