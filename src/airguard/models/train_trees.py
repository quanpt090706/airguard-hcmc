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
from airguard.data.load import TIMEZONE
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
BLEND_NAME = "rf_blend"
# Chọn mô hình/trọng số trên nửa đầu tháng 5; nửa sau chỉ hiệu chỉnh khoảng.
# Bỏ các giờ phát có nhãn 24 giờ chạm hoặc vượt mốc này.
BLEND_SELECTION_END = pd.Timestamp("2021-05-16", tz=TIMEZONE)
BLEND_WEIGHTS = tuple(round(step / 10, 1) for step in range(11))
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
            if part.model.iloc[0] in {"rf_multi", BLEND_NAME}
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


def _blend_panel(
    frame: pd.DataFrame, split: str, horizon: int, pollutant: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Ghép các dự báo cùng khóa, lấy nhãn đúng thứ tự panel."""
    part = frame.loc[
        frame.split.eq(split)
        & frame.horizon.eq(horizon)
        & frame.pollutant.eq(pollutant)
    ]
    keys = ["station", "issued_at"]
    if part.duplicated([*keys, "model"]).any():
        raise ValueError("Trùng khóa khi chọn dự báo kết hợp")
    panel = part.pivot(index=keys, columns="model", values="y_pred").sort_index()
    needed = ("rf_multi", "rf_single", "persistence", "same_hour")
    if (
        not set(needed).issubset(panel.columns)
        or panel[list(needed)].isna().any().any()
    ):
        raise ValueError("Thiếu dự báo đầu vào cho phương án kết hợp")
    truth = (
        part.loc[part.model.eq("rf_multi")]
        .set_index(keys)["y_true"]
        .reindex(panel.index)
    )
    if truth.isna().any():
        raise ValueError("Thiếu nhãn cho phương án kết hợp")
    return panel, truth


def select_blends(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chọn cách ghép RF với baseline bằng MAE nửa đầu Validation.

    Mỗi cặp mốc/chất có một trọng số toàn cục. Test không tham gia chọn.
    """
    predictions, choices = [], []
    for horizon in HORIZONS:
        for pollutant in POLLUTANTS:
            validation, truth = _blend_panel(frame, "validation", horizon, pollutant)
            issued = validation.index.get_level_values("issued_at")
            early = issued + pd.Timedelta(hours=max(HORIZONS)) < BLEND_SELECTION_END
            late = issued >= BLEND_SELECTION_END
            if not early.any() or not late.any():
                raise ValueError("Validation cần có mẫu ở hai phía mốc chọn blend")
            candidates = []
            for forest in ("rf_multi", "rf_single"):
                for baseline in ("persistence", "same_hour"):
                    for weight in BLEND_WEIGHTS:
                        estimate = (
                            weight * validation.loc[early, forest]
                            + (1 - weight) * validation.loc[early, baseline]
                        )
                        mae = float(np.abs(estimate - truth.loc[early]).mean())
                        candidates.append((mae, forest, baseline, weight))
            selected_mae, forest, baseline, weight = min(candidates)
            late_pred = (
                weight * validation.loc[late, forest]
                + (1 - weight) * validation.loc[late, baseline]
            )
            choices.append(
                {
                    "horizon": horizon,
                    "pollutant": pollutant,
                    "forest": forest,
                    "baseline": baseline,
                    "forest_weight": weight,
                    "selection_end_exclusive": BLEND_SELECTION_END.isoformat(),
                    "n_selection": int(early.sum()),
                    "n_late_validation": int(late.sum()),
                    "n_purged": int((~early & ~late).sum()),
                    "selection_mae": selected_mae,
                    "late_validation_mae": float(
                        np.abs(late_pred - truth.loc[late]).mean()
                    ),
                    "late_persistence_mae": float(
                        np.abs(
                            validation.loc[late, "persistence"] - truth.loc[late]
                        ).mean()
                    ),
                }
            )
            for split in ("validation", "test"):
                panel, target = (
                    (validation, truth)
                    if split == "validation"
                    else _blend_panel(frame, split, horizon, pollutant)
                )
                estimate = weight * panel[forest] + (1 - weight) * panel[baseline]
                rows = panel.index.to_frame(index=False)
                rows["horizon"] = horizon
                rows["pollutant"] = pollutant
                rows["model"] = BLEND_NAME
                rows["split"] = split
                rows["y_true"] = target.to_numpy()
                rows["y_pred"] = estimate.to_numpy()
                predictions.append(rows)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(choices)


def daily_bootstrap_gain(frame: pd.DataFrame, draws: int = 2000) -> pd.DataFrame:
    """Khoảng thực nghiệm cho mức giảm MAE, lấy lại mẫu theo ngày thay vì từng giờ."""
    test = frame.loc[frame.split.eq("test")]
    keys = ["station", "issued_at", "horizon", "pollutant"]
    blend = test.loc[test.model.eq(BLEND_NAME), [*keys, "y_true", "y_pred"]]
    baseline = test.loc[test.model.eq("persistence"), [*keys, "y_pred"]]
    paired = blend.merge(
        baseline, on=keys, validate="one_to_one", suffixes=("", "_baseline")
    )
    if len(paired) != len(blend) or len(paired) != len(baseline):
        raise ValueError("Không ghép được mọi dự báo để ước lượng sai số")
    paired["gain"] = (paired.y_true - paired.y_pred_baseline).abs() - (
        paired.y_true - paired.y_pred
    ).abs()
    paired["day"] = paired.issued_at.dt.floor("D")
    random = np.random.default_rng(RANDOM_STATE)
    result = []
    for (horizon, pollutant), part in paired.groupby(["horizon", "pollutant"]):
        daily = part.groupby("day").gain.agg(["sum", "size"])
        indices = random.integers(0, len(daily), size=(draws, len(daily)))
        sums, sizes = daily["sum"].to_numpy(), daily["size"].to_numpy()
        gains = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
        low, high = np.quantile(gains, [0.025, 0.975])
        result.append(
            {
                "horizon": horizon,
                "pollutant": pollutant,
                "mae_gain": float(part.gain.mean()),
                "ci_low": float(low),
                "ci_high": float(high),
                "n_days": len(daily),
                "n_samples": len(part),
                "draws": draws,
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
            BLEND_NAME,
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
    rf = frame.loc[frame.model.isin(("rf_multi", BLEND_NAME))]
    if not (
        np.isfinite(rf[["low", "high"]].to_numpy()).all()
        and rf.low.le(rf.y_pred).all()
        and rf.y_pred.le(rf.high).all()
    ):
        raise ValueError("Khoảng dự báo RF không bao quanh giá trị dự báo")


def run(root: Path) -> None:
    """Huấn luyện trên Train, chọn trên Validation rồi xuất đánh giá Test."""
    processed, reports = root / "data" / "processed", root / "reports"
    samples, _, scalers_y = load_dataset(processed)
    partitions = {
        name: samples.loc[samples.split.eq(name)].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }
    train, validation = partitions["train"], partitions["validation"]
    if any(part.empty for part in partitions.values()):
        raise ValueError("Thiếu một tập dữ liệu")
    selection = validation.loc[
        validation.issued_at + pd.Timedelta(hours=max(HORIZONS)) < BLEND_SELECTION_END
    ]
    calibration = validation.loc[validation.issued_at.ge(BLEND_SELECTION_END)]
    if selection.empty or calibration.empty:
        raise ValueError("Validation cần hai khoảng thời gian để chọn và hiệu chỉnh")

    models: dict[tuple[str, int, str | None], TreeModel] = {}
    choices, trials, importances = [], [], []
    for horizon in HORIZONS:
        columns = target_columns((horizon,))
        scaler = scalers_y[horizon]
        Y_train = scaler.transform(train[columns])
        Y_val = scaler.transform(selection[columns])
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
                selection[FEATURE_COLUMNS],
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

    # Model cây đã chọn trên Validation; Test chỉ tham gia xuất dự báo và đánh giá.
    # Trọng số blend và khoảng dự báo bên dưới chỉ học từ Validation.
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
    blended, blend_choices = select_blends(frame)
    frame = pd.concat([frame, blended], ignore_index=True)
    frame["low"], frame["high"] = np.nan, np.nan
    intervals = []
    for model_name in ("rf_multi", BLEND_NAME):
        for horizon in HORIZONS:
            for pollutant in POLLUTANTS:
                selected = (
                    frame.model.eq(model_name)
                    & frame.horizon.eq(horizon)
                    & frame.pollutant.eq(pollutant)
                )
                val = selected & frame.split.eq("validation")
                val &= frame.issued_at.ge(BLEND_SELECTION_END)
                width = rf_interval_width(
                    frame.loc[val, "y_true"] - frame.loc[val, "y_pred"]
                )
                frame.loc[selected, "low"] = np.maximum(
                    0, frame.loc[selected, "y_pred"] - width
                )
                frame.loc[selected, "high"] = frame.loc[selected, "y_pred"] + width
                intervals.append(
                    {
                        "model": model_name,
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
        "selection_rows": len(selection),
        "calibration_rows": len(calibration),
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
        "blend_selection": blend_choices.to_dict(orient="records"),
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
    blend_choices.to_csv(reports / "tree_blend_choices.csv", index=False)
    scores = _scores(frame)
    scores.to_csv(reports / "tree_metrics.csv", index=False)
    daily_bootstrap_gain(frame).to_csv(
        reports / "tree_blend_uncertainty.csv", index=False
    )
    print(
        scores.loc[
            (scores.split.eq("test")) & (scores.station.eq(ALL_STATIONS)),
            ["model", "horizon", "pollutant", "mae", "rmse", "r2", "coverage"],
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(Path.cwd())
