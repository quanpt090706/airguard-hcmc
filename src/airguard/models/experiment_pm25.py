"""Select and package PM2.5 Random Forests for GitHub issue #6."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from airguard.config import POLLUTANTS
from airguard.data.load import TIMEZONE
from airguard.features.build import FEATURE_COLUMNS
from airguard.features.split import load_dataset
from airguard.models.pm25_residual import (
    PM25Baseline,
    PM25FinalPredictor,
    PM25ResidualForest,
    features,
    history_for_samples,
    long_history_baseline,
    training_targets,
)
from airguard.models.train_trees import BLEND_SELECTION_END
from airguard.models.trees import fit_rf_multi, fit_rf_single, rf_interval_width

HORIZONS = (6, 24)
PARAMS = {"n_estimators": 96, "min_samples_leaf": 50, "max_features": 0.7}
SEEDS = (42, 43, 44)
VARIANTS = ("log", "residual", "residual_cycle", "residual_cycle_63")
FOLDS = (
    ("2021-04-12", "2021-04-19"),
    ("2021-04-21", "2021-04-28"),
    ("2021-04-30", "2021-05-07"),
)


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def _fit_model(
    train: pd.DataFrame,
    train_history: np.ndarray,
    horizon: int,
    variant: str,
    kind: str,
    seed: int,
) -> PM25ResidualForest:
    if variant not in VARIANTS or kind not in ("rf_multi", "rf_single"):
        raise ValueError("Phương án RF không hợp lệ")
    cycle = PM25Baseline.fit(train, train_history, use_cycle="cycle" in variant)
    train_base = (
        cycle.predict(train, train_history, horizon) if variant != "log" else None
    )
    X_train = features(train, train_history, horizon, full_63=variant.endswith("_63"))
    Y_train, scaler = training_targets(train, horizon, train_base)
    params = {**PARAMS, "random_state": seed}
    model = (
        fit_rf_multi(X_train, Y_train, params)
        if kind == "rf_multi"
        else fit_rf_single(X_train, Y_train.pm25, "pm25", params)
    )
    return PM25ResidualForest(model, scaler, cycle, horizon, variant, kind)


def _fit_predict(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    train_history: np.ndarray,
    evaluate_history: np.ndarray,
    horizon: int,
    variant: str,
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one forest from the supplied past window; return raw-unit predictions."""
    fitted = _fit_model(train, train_history, horizon, variant, kind, seed)
    predictions = fitted.predict(evaluate, evaluate_history)
    eval_base = (
        fitted.baseline.predict(evaluate, evaluate_history, horizon)
        if variant != "log"
        else None
    )
    return predictions, eval_base if eval_base is not None else np.full(
        len(evaluate), np.nan
    )


def _rows(
    part: pd.DataFrame, predictions: np.ndarray, horizon: int, name: str, split: str
) -> pd.DataFrame:
    names = tuple(POLLUTANTS) if predictions.shape[1] == len(POLLUTANTS) else ("pm25",)
    tables = []
    for index, pollutant in enumerate(names):
        tables.append(
            pd.DataFrame(
                {
                    "station": part.station.to_numpy(),
                    "issued_at": part.issued_at.to_numpy(),
                    "horizon": horizon,
                    "pollutant": pollutant,
                    "model": name,
                    "split": split,
                    "y_true": part[f"y_{pollutant}_{horizon}h"].to_numpy(),
                    "y_pred": predictions[:, index],
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def _score_rows(rows: pd.DataFrame, *, section: str) -> list[dict]:
    records = []
    for (model, horizon, pollutant), group in rows.groupby(
        ["model", "horizon", "pollutant"]
    ):
        truth = group.y_true.to_numpy()
        forecast = group.y_pred.to_numpy()
        records.append(
            {
                "section": section,
                "model": model,
                "horizon": horizon,
                "pollutant": pollutant,
                "n": len(group),
                **_metrics(truth, forecast),
            }
        )
    return records


def _old_predictions(root: Path, selected: pd.DataFrame) -> pd.DataFrame:
    """Use the previously frozen RF and baseline predictions on exactly these keys."""
    reference_models = ("rf_blend", "persistence", "same_hour", "rf_multi", "rf_single")
    if selected.duplicated(["station", "issued_at", "split"]).any():
        raise ValueError("Mẫu đối chứng bị trùng khóa")
    old = pd.read_parquet(root / "data" / "processed" / "tree_predictions.parquet")
    old = old.loc[old.model.isin(reference_models) & old.horizon.isin(HORIZONS)]
    keys = selected[["station", "issued_at", "split"]]
    joined = old.merge(
        keys, on=["station", "issued_at", "split"], validate="many_to_one"
    )
    prediction_keys = ["station", "issued_at", "split", "horizon", "pollutant", "model"]
    expected_n = len(selected) * len(reference_models) * len(HORIZONS) * len(POLLUTANTS)
    if len(joined) != expected_n or joined.duplicated(prediction_keys).any():
        raise ValueError("Dự báo đối chứng thiếu hoặc trùng khóa")
    if (
        set(joined.model) != set(reference_models)
        or set(joined.horizon) != set(HORIZONS)
        or set(joined.pollutant) != set(POLLUTANTS)
        or not np.isfinite(joined[["y_true", "y_pred"]].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Dự báo đối chứng thiếu model hoặc chứa giá trị lỗi")
    truth = selected.set_index(["station", "issued_at"])
    for (horizon, pollutant), group in joined.groupby(["horizon", "pollutant"]):
        matching = truth.loc[
            pd.MultiIndex.from_frame(group[["station", "issued_at"]]),
            f"y_{pollutant}_{horizon}h",
        ].to_numpy()
        if not np.allclose(group.y_true.to_numpy(), matching):
            raise ValueError("Nhãn đối chứng không khớp mẫu hiện tại")
    return joined[
        [
            "station",
            "issued_at",
            "horizon",
            "pollutant",
            "model",
            "split",
            "y_true",
            "y_pred",
        ]
    ]


def _check_partitions(
    samples: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if samples.split.value_counts().to_dict() != {
        "train": 4517,
        "validation": 2676,
        "test": 3609,
    }:
        raise ValueError("Số mẫu không khớp mốc chia của Issue #6")
    train = samples.loc[samples.split.eq("train")].reset_index(drop=True)
    validation = samples.loc[samples.split.eq("validation")].reset_index(drop=True)
    test = samples.loc[samples.split.eq("test")].reset_index(drop=True)
    selection = validation.loc[
        validation.issued_at + pd.Timedelta(hours=24) < BLEND_SELECTION_END
    ].reset_index(drop=True)
    calibration = validation.loc[
        validation.issued_at.ge(BLEND_SELECTION_END)
    ].reset_index(drop=True)
    if (len(selection), len(calibration)) != (1151, 1384):
        raise ValueError("Phần chọn và hiệu chỉnh Validation không khớp")
    return train, selection, calibration, test


def _history(inputs: pd.DataFrame, part: pd.DataFrame) -> np.ndarray:
    return history_for_samples(inputs, part)


def _linear_controls(
    train: pd.DataFrame, selection: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit untuned Linear/Ridge controls on the same Train rows and 63 X columns."""
    sx = StandardScaler().fit(train[FEATURE_COLUMNS])
    train_x = sx.transform(train[FEATURE_COLUMNS])
    selection_x = sx.transform(selection[FEATURE_COLUMNS])
    test_x = sx.transform(test[FEATURE_COLUMNS])
    early, later = [], []
    for horizon in HORIZONS:
        sy = StandardScaler().fit(train[[f"y_pm25_{horizon}h"]])
        train_y = sy.transform(train[[f"y_pm25_{horizon}h"]]).ravel()
        for name, model in (
            ("linear", LinearRegression()),
            ("ridge_10", Ridge(alpha=10)),
        ):
            fitted = model.fit(train_x, train_y)
            selected = np.maximum(
                0, sy.inverse_transform(fitted.predict(selection_x).reshape(-1, 1))
            )
            tested = np.maximum(
                0, sy.inverse_transform(fitted.predict(test_x).reshape(-1, 1))
            )
            early.append(_rows(selection, selected, horizon, name, "selection"))
            later.append(_rows(test, tested, horizon, name, "test"))
    return pd.concat(early, ignore_index=True), pd.concat(later, ignore_index=True)


def _blend_panel(
    frame: pd.DataFrame, forest: str, alternative: str, horizon: int
) -> pd.DataFrame:
    keys = ["station", "issued_at", "horizon", "pollutant", "split"]
    part = frame.loc[frame.horizon.eq(horizon) & frame.pollutant.eq("pm25")]
    left = part.loc[part.model.eq(forest), [*keys, "y_true", "y_pred"]].rename(
        columns={"y_pred": "forest"}
    )
    right = part.loc[part.model.eq(alternative), [*keys, "y_true", "y_pred"]].rename(
        columns={"y_true": "other_truth", "y_pred": "other"}
    )
    panel = left.merge(right, on=keys, validate="one_to_one")
    if len(panel) != len(left) or not np.allclose(panel.y_true, panel.other_truth):
        raise ValueError("Không thể ghép tổ hợp trên cùng khóa và nhãn")
    return panel


def _blend_trials(
    development: pd.DataFrame, test: pd.DataFrame, choices: list[dict]
) -> pd.DataFrame:
    """Choose each weight on early Validation, then evaluate that fixed weight."""
    records = []
    for choice in choices:
        horizon, forest = choice["horizon"], choice["model"]
        for alternative in ("persistence", "same_hour", "linear", "ridge_10"):
            early = _blend_panel(development, forest, alternative, horizon)
            later = _blend_panel(test, forest, alternative, horizon)
            for criterion in ("mae", "rmse"):
                trials = []
                for step in range(11):
                    weight = step / 10
                    prediction = weight * early.forest + (1 - weight) * early.other
                    trials.append(
                        (float(_metrics(early.y_true, prediction)[criterion]), weight)
                    )
                _, weight = min(trials)
                early_prediction = weight * early.forest + (1 - weight) * early.other
                test_prediction = weight * later.forest + (1 - weight) * later.other
                threshold = later.y_true.quantile(0.95)
                high = later.y_true.ge(threshold)
                records.append(
                    {
                        "horizon": horizon,
                        "forest": forest,
                        "other": alternative,
                        "selection_criterion": criterion,
                        "forest_weight": weight,
                        "selection_n": len(early),
                        **{
                            f"selection_{key}": value
                            for key, value in _metrics(
                                early.y_true, early_prediction
                            ).items()
                        },
                        "test_n": len(later),
                        **{
                            f"test_{key}": value
                            for key, value in _metrics(
                                later.y_true, test_prediction
                            ).items()
                        },
                        "test_high_n": int(high.sum()),
                        "test_high_mae": float(
                            mean_absolute_error(
                                later.y_true[high], test_prediction[high]
                            )
                        ),
                    }
                )
    return pd.DataFrame(records)


def _paired_day_gains(
    test: pd.DataFrame, choices: list[dict], draws: int = 2000
) -> pd.DataFrame:
    """Descriptive paired uncertainty that preserves each station-hour day block."""
    records = []
    for choice in choices:
        panel = _blend_panel(test, choice["model"], "rf_blend", choice["horizon"])
        panel["day"] = panel.issued_at.dt.date
        panel["old_abs"] = np.abs(panel.y_true - panel.other)
        panel["new_abs"] = np.abs(panel.y_true - panel.forest)
        panel["old_sq"] = (panel.y_true - panel.other) ** 2
        panel["new_sq"] = (panel.y_true - panel.forest) ** 2
        daily = panel.groupby("day", as_index=False).agg(
            n=("y_true", "size"),
            old_abs=("old_abs", "sum"),
            new_abs=("new_abs", "sum"),
            old_sq=("old_sq", "sum"),
            new_sq=("new_sq", "sum"),
        )
        rng = np.random.default_rng(42)
        values = daily[["n", "old_abs", "new_abs", "old_sq", "new_sq"]].to_numpy(
            dtype=float
        )
        indices = rng.integers(0, len(daily), size=(draws, len(daily)))
        counts = values[indices].sum(axis=1)
        n = counts[:, 0]
        mae_gain = (counts[:, 1] - counts[:, 2]) / n
        rmse_gain = np.sqrt(counts[:, 3] / n) - np.sqrt(counts[:, 4] / n)
        actual_n = len(panel)
        records.append(
            {
                "model": choice["model"],
                "horizon": choice["horizon"],
                "reference": "rf_blend",
                "n": actual_n,
                "n_days": len(daily),
                "mae_gain": float(
                    (panel.old_abs.sum() - panel.new_abs.sum()) / actual_n
                ),
                "mae_ci_low": float(np.quantile(mae_gain, 0.025)),
                "mae_ci_high": float(np.quantile(mae_gain, 0.975)),
                "rmse_gain": float(
                    np.sqrt(panel.old_sq.mean()) - np.sqrt(panel.new_sq.mean())
                ),
                "rmse_ci_low": float(np.quantile(rmse_gain, 0.025)),
                "rmse_ci_high": float(np.quantile(rmse_gain, 0.975)),
            }
        )
    return pd.DataFrame(records)


def run(root: Path) -> None:
    """Select on development data, then audit the frozen choice on Test."""
    processed = root / "data" / "processed"
    samples, _, _ = load_dataset(processed)
    train, selection, calibration, test = _check_partitions(samples)
    inputs = pd.read_parquet(processed / "inputs.parquet")
    train_history = _history(inputs, train)
    selection_history = _history(inputs, selection)
    calibration_history = _history(inputs, calibration)

    cv_records = []
    for start_date, stop_date in FOLDS:
        start = pd.Timestamp(start_date, tz=TIMEZONE)
        stop = pd.Timestamp(stop_date, tz=TIMEZONE)
        # Every training label up to +24h must precede the evaluation window.
        fit_mask = train.issued_at + pd.Timedelta(hours=24) < start
        eval_mask = train.issued_at.ge(start) & train.issued_at.lt(stop)
        fit = train.loc[fit_mask].reset_index(drop=True)
        evaluate = train.loc[eval_mask].reset_index(drop=True)
        fit_history = train_history[fit_mask.to_numpy()]
        eval_history = train_history[eval_mask.to_numpy()]
        if len(fit) < 1000 or len(evaluate) < 100:
            raise ValueError("Cửa sổ thời gian quá ít mẫu")
        for horizon in HORIZONS:
            truth = evaluate[f"y_pm25_{horizon}h"].to_numpy()
            for variant in VARIANTS:
                for kind in ("rf_multi", "rf_single"):
                    prediction, _ = _fit_predict(
                        fit,
                        evaluate,
                        fit_history,
                        eval_history,
                        horizon,
                        variant,
                        kind,
                        SEEDS[0],
                    )
                    cv_records.append(
                        {
                            "window": start_date,
                            "train_n": len(fit),
                            "evaluation_n": len(evaluate),
                            "model": f"{kind}_{variant}",
                            "horizon": horizon,
                            **_metrics(truth, prediction[:, 0]),
                        }
                    )
            short = PM25Baseline.fit(fit, fit_history, use_cycle=True)
            long_log = long_history_baseline(
                inputs,
                evaluate,
                horizon,
                short.predict(evaluate, eval_history, horizon),
            )
            cv_records.append(
                {
                    "window": start_date,
                    "train_n": len(fit),
                    "evaluation_n": len(evaluate),
                    "model": "long_history_28d",
                    "horizon": horizon,
                    **_metrics(truth, np.maximum(0, np.expm1(long_log))),
                }
            )
        print(
            f"CV {start_date}: Train {len(fit)}, evaluation {len(evaluate)}", flush=True
        )

    development_rows = []
    for horizon in HORIZONS:
        for variant in VARIANTS:
            for kind in ("rf_multi", "rf_single"):
                name = f"{kind}_{variant}"
                predicted, _ = _fit_predict(
                    train,
                    selection,
                    train_history,
                    selection_history,
                    horizon,
                    variant,
                    kind,
                    SEEDS[0],
                )
                development_rows.append(
                    _rows(selection, predicted, horizon, name, "selection")
                )
                print(f"Validation {name}/{horizon}h", flush=True)
    dev_frame = pd.concat(development_rows, ignore_index=True)
    long_fallback = PM25Baseline.fit(train, train_history, use_cycle=True)
    long_selection = []
    for horizon in HORIZONS:
        long_log = long_history_baseline(
            inputs,
            selection,
            horizon,
            long_fallback.predict(selection, selection_history, horizon),
        )
        long_selection.append(
            _rows(
                selection,
                np.maximum(0, np.expm1(long_log)).reshape(-1, 1),
                horizon,
                "long_history_28d",
                "selection",
            )
        )
    dev_frame = pd.concat([dev_frame, *long_selection], ignore_index=True)
    old_selection = _old_predictions(root, selection.assign(split="validation"))
    old_selection = old_selection.loc[old_selection.issued_at.isin(selection.issued_at)]
    old_selection = old_selection.assign(split="selection")
    dev_frame = pd.concat([dev_frame, old_selection], ignore_index=True)
    selection_scores = pd.DataFrame(_score_rows(dev_frame, section="selection"))

    # Equal relative weight for MAE and RMSE. This ranking is frozen before Test.
    choices = []
    for horizon in HORIZONS:
        score = selection_scores.loc[
            (selection_scores.horizon.eq(horizon))
            & selection_scores.pollutant.eq("pm25")
        ]
        reference = score.loc[score.model.eq("rf_blend")].iloc[0]
        candidate = score.loc[score.model.str.contains("_log|_residual")].copy()
        candidate["selection_objective"] = (
            candidate.mae / reference.mae + candidate.rmse / reference.rmse
        )
        winner = candidate.sort_values(["selection_objective", "model"]).iloc[0]
        choices.append(
            {
                "horizon": horizon,
                "model": winner.model,
                "selection_objective": float(winner.selection_objective),
                "selection_mae": float(winner.mae),
                "selection_rmse": float(winner.rmse),
            }
        )

    # No Test labels are read above this point. Predict every diagnostic candidate
    # for transparent comparisons; the chosen model remains fixed.
    test_history = _history(inputs, test)
    test_rows = []
    for horizon in HORIZONS:
        for variant in VARIANTS:
            for kind in ("rf_multi", "rf_single"):
                name = f"{kind}_{variant}"
                predicted, _ = _fit_predict(
                    train,
                    test,
                    train_history,
                    test_history,
                    horizon,
                    variant,
                    kind,
                    SEEDS[0],
                )
                test_rows.append(_rows(test, predicted, horizon, name, "test"))
    old_test = _old_predictions(root, test)
    test_frame = pd.concat([*test_rows, old_test], ignore_index=True)
    long_test = []
    for horizon in HORIZONS:
        long_log = long_history_baseline(
            inputs,
            test,
            horizon,
            long_fallback.predict(test, test_history, horizon),
        )
        long_test.append(
            _rows(
                test,
                np.maximum(0, np.expm1(long_log)).reshape(-1, 1),
                horizon,
                "long_history_28d",
                "test",
            )
        )
    test_frame = pd.concat([test_frame, *long_test], ignore_index=True)

    # Controls are evaluated after the RF choice is frozen. The baseline-only
    # control uses the exact fitted cycle of that chosen residual variant.
    baseline_early, baseline_test = [], []
    for choice in choices:
        horizon = choice["horizon"]
        variant = choice["model"].removeprefix("rf_multi_").removeprefix("rf_single_")
        if variant == "log":
            continue
        baseline = PM25Baseline.fit(train, train_history, use_cycle="cycle" in variant)
        selected = np.maximum(
            0, np.expm1(baseline.predict(selection, selection_history, horizon))
        )
        tested = np.maximum(0, np.expm1(baseline.predict(test, test_history, horizon)))
        baseline_early.append(
            _rows(
                selection,
                selected.reshape(-1, 1),
                horizon,
                "issue6_baseline",
                "selection",
            )
        )
        baseline_test.append(
            _rows(test, tested.reshape(-1, 1), horizon, "issue6_baseline", "test")
        )
    if baseline_early:
        dev_frame = pd.concat([dev_frame, *baseline_early], ignore_index=True)
        test_frame = pd.concat([test_frame, *baseline_test], ignore_index=True)
    linear_early, linear_test = _linear_controls(train, selection, test)
    dev_frame = pd.concat([dev_frame, linear_early], ignore_index=True)
    test_frame = pd.concat([test_frame, linear_test], ignore_index=True)
    selection_scores = pd.DataFrame(_score_rows(dev_frame, section="selection"))
    blends = _blend_trials(dev_frame, test_frame, choices)
    uncertainty = _paired_day_gains(test_frame, choices)
    test_scores = pd.DataFrame(_score_rows(test_frame, section="test"))

    station_records = []
    high_records = []
    for (model, horizon, pollutant, station), group in test_frame.groupby(
        ["model", "horizon", "pollutant", "station"]
    ):
        station_records.append(
            {
                "model": model,
                "horizon": horizon,
                "pollutant": pollutant,
                "station": station,
                "n": len(group),
                **_metrics(group.y_true, group.y_pred),
            }
        )
    for (horizon, pollutant), group in test_frame.loc[
        test_frame.pollutant.eq("pm25")
    ].groupby(["horizon", "pollutant"]):
        threshold = group.loc[group.model.eq("persistence"), "y_true"].quantile(0.95)
        for model, subset in group.groupby("model"):
            high = subset.loc[subset.y_true.ge(threshold)]
            high_records.append(
                {
                    "model": model,
                    "horizon": horizon,
                    "pollutant": pollutant,
                    "threshold": float(threshold),
                    "n": len(high),
                    **_metrics(high.y_true, high.y_pred),
                }
            )

    seed_records = []
    interval_records = []
    models_dir = root / "models"
    models_dir.mkdir(exist_ok=True)
    for choice in choices:
        horizon = choice["horizon"]
        kind = "rf_multi" if choice["model"].startswith("rf_multi_") else "rf_single"
        variant = choice["model"].removeprefix(kind + "_")
        for seed in SEEDS:
            predicted, _ = _fit_predict(
                train, test, train_history, test_history, horizon, variant, kind, seed
            )
            seed_records.append(
                {
                    "model": choice["model"],
                    "horizon": horizon,
                    "seed": seed,
                    **_metrics(test[f"y_pm25_{horizon}h"], predicted[:, 0]),
                }
            )
        calibrated, _ = _fit_predict(
            train,
            calibration,
            train_history,
            calibration_history,
            horizon,
            variant,
            kind,
            SEEDS[0],
        )
        selected_test = test_frame.loc[
            (test_frame.model.eq(choice["model"]))
            & (test_frame.horizon.eq(horizon))
            & (test_frame.pollutant.eq("pm25"))
        ]
        width = rf_interval_width(
            pd.Series(calibration[f"y_pm25_{horizon}h"].to_numpy() - calibrated[:, 0])
        )
        interval_records.append(
            {
                "model": choice["model"],
                "horizon": horizon,
                "width": width,
                "n_calibration": len(calibration),
                "test_coverage": float(
                    (
                        (
                            selected_test.y_true
                            >= np.maximum(0, selected_test.y_pred - width)
                        )
                        & (selected_test.y_true <= selected_test.y_pred + width)
                    ).mean()
                ),
            }
        )
        final_model = _fit_model(train, train_history, horizon, variant, kind, SEEDS[0])
        if not np.allclose(
            final_model.predict(test, test_history)[:, 0],
            selected_test.y_pred.to_numpy(),
        ):
            raise ValueError("Model lưu không khớp dự báo đã chấm")
        joblib.dump(
            PM25FinalPredictor(final_model, width),
            models_dir / f"pm25_issue6_{horizon}h.joblib",
        )

    # Keep the published PR #8 scores intact for the independent temporal check.
    reports = processed / "issue6_reports"
    reports.mkdir(exist_ok=True)
    pd.DataFrame(cv_records).to_csv(reports / "issue6_cv.csv", index=False)
    selection_scores.to_csv(reports / "issue6_selection.csv", index=False)
    test_scores.to_csv(reports / "issue6_test.csv", index=False)
    pd.DataFrame(station_records).to_csv(reports / "issue6_stations.csv", index=False)
    pd.DataFrame(high_records).to_csv(reports / "issue6_high_pm.csv", index=False)
    pd.DataFrame(seed_records).to_csv(reports / "issue6_seeds.csv", index=False)
    pd.DataFrame(interval_records).to_csv(reports / "issue6_intervals.csv", index=False)
    blends.to_csv(reports / "issue6_blends.csv", index=False)
    uncertainty.to_csv(reports / "issue6_uncertainty.csv", index=False)
    test_frame.to_parquet(processed / "issue6_test_predictions.parquet", index=False)
    manifest = {
        "issue": 6,
        "seed": SEEDS[0],
        "seed_checks": SEEDS,
        "scikit_learn": sklearn.__version__,
        "params": PARAMS,
        "horizons": HORIZONS,
        "variants": VARIANTS,
        "folds": FOLDS,
        "train_n": len(train),
        "selection_n": len(selection),
        "purged_validation_n": 2676 - len(selection) - len(calibration),
        "calibration_n": len(calibration),
        "test_n": len(test),
        "selection_objective": "MAE/RF-blend-MAE + RMSE/RF-blend-RMSE on early Validation",
        "choices_before_test": choices,
        "long_history_control": "28 previous days, target hour +/-1, 14-day recency half-life, train-only 24-hour fallback",
        "final_model_files": [
            f"models/pm25_issue6_{horizon}h.joblib" for horizon in HORIZONS
        ],
        "test_was_previously_seen": True,
    }
    (reports / "issue6_config.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(pd.DataFrame(choices).to_string(index=False), flush=True)
    print(
        test_scores.loc[test_scores.pollutant.eq("pm25")].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(Path.cwd())
