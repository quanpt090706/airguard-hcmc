"""Chấm mô hình đã khóa từ 2021 trên kỳ 2022 và kiểm chứng RF mới cho PM2.5.

Chỉ suy luận bằng model, trọng số và độ rộng khoảng đã lưu. Không fit lại gì ở đây.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from airguard.config import ALL_STATIONS, HORIZONS, MODELS, POLLUTANTS
from airguard.evaluation.intervals import apply_interval, interval_coverage
from airguard.evaluation.metrics import regression_metrics
from airguard.features.build import FEATURE_COLUMNS
from airguard.features.split import KEYS, load_dataset, truth_table
from airguard.features.temporal import TEMPORAL_STATIONS
from airguard.models.baselines import FORECAST_KEYS
from airguard.models.linear import predict_concentration, regression_path
from airguard.models.pm25_residual import history_for_samples, long_history_baseline
from airguard.models.train_trees import _predict_raw
from airguard.models.trees import model_path

# Commit của PR #8 chứa mã và cấu hình RF mới được đánh giá.
RF_NEW_COMMIT = "29ee5d1d319177fb67acc5602eaadaa8eba4100f"
PERIOD_2021, PERIOD_2022 = "test", "temporal_test"
PERIOD_LABELS = {PERIOD_2021: "2021", PERIOD_2022: "2022"}
SAMPLE_COUNTS = {
    PERIOD_2021: {2: 739, 3: 667, 4: 829, 6: 751},
    PERIOD_2022: {2: 1362, 3: 857, 4: 1133, 6: 1359},
}
ROW_KEYS = [*FORECAST_KEYS, "split"]
COLUMNS = [*ROW_KEYS, "model", "y_true", "y_pred"]
RF_OLD, RF_NEW = "rf_blend", "rf_residual"
BASE_24H, LONG_28D = "base_24h", "history_28d"
PM25_MODELS = (RF_OLD, RF_NEW, BASE_24H, LONG_28D)
PM25_HORIZONS = (6, 24)
HIGH_QUANTILE = 0.95
REFERENCES = ("persistence", "same_hour", "linear")
STORED_MODELS = {
    "tree_predictions": ("tree_multi", "rf_multi", "rf_single", RF_OLD, "persistence", "same_hour"),
    "regression_predictions": ("ridge", "lasso", "svr"),
}
# Ngưỡng tuyệt đối cho MAE, RMSE (µg/m³) và R² khi huấn luyện lại RF trên máy khác.
RF_SCORE_ATOL = (0.002, 0.002, 0.0005)


def check_forecasts(frame: pd.DataFrame, truth: pd.DataFrame, models: tuple) -> None:
    """Mỗi model phải phủ đúng mọi khóa của truth, không trùng và khớp nhãn."""
    if frame.model.isna().any() or frame.model.eq("").any():
        raise ValueError("Tên model trống")
    if set(frame.model) != set(models):
        raise ValueError(f"Sai tập model: {sorted(set(frame.model) ^ set(models))}")
    for model, part in frame.groupby("model"):
        if part.duplicated(ROW_KEYS).any():
            raise ValueError(f"{model}: trùng khóa dự báo")
        joined = part.merge(
            truth, on=ROW_KEYS, how="outer", suffixes=("", "_truth"),
            validate="one_to_one", indicator=True,
        )
        if joined._merge.ne("both").any():
            raise ValueError(f"{model}: thiếu hoặc thừa khóa dự báo")
        if not np.allclose(joined.y_true, joined.y_true_truth, rtol=0, atol=1e-9):
            raise ValueError(f"{model}: nhãn không khớp")
        if not np.isfinite(part.y_pred.to_numpy(dtype=float)).all():
            raise ValueError(f"{model}: dự báo không hữu hạn")


def _long_rows(
    samples: pd.DataFrame, horizon: int, model: str, values: dict[str, np.ndarray]
) -> pd.DataFrame:
    return pd.concat([
        samples[[*KEYS, "split"]].assign(
            horizon=horizon, pollutant=pollutant, model=model,
            y_true=samples[f"y_{pollutant}_{horizon}h"], y_pred=predicted,
        )
        for pollutant, predicted in values.items()
    ], ignore_index=True)[COLUMNS]


def predict_saved_models(
    root: Path, samples: pd.DataFrame, references: pd.DataFrame
) -> pd.DataFrame:
    """Dự báo sáu model đã lưu và RF kết hợp theo trọng số chọn từ Validation."""
    _, scaler_x, scalers_y = load_dataset(root / "data" / "processed")
    manifest = json.loads((root / "models" / "tree_manifest.json").read_text(encoding="utf-8"))
    choices = {(c["horizon"], c["pollutant"]): c for c in manifest["blend_selection"]}
    X = samples[FEATURE_COLUMNS]
    X_scaled = scaler_x.transform(X)
    names = list(POLLUTANTS)
    parts = []
    for horizon in HORIZONS:
        scaler = scalers_y[horizon]
        raw = {}
        for kind in ("tree_multi", "rf_multi"):
            model = joblib.load(model_path(root, kind, horizon))
            raw[kind] = dict(zip(names, _predict_raw(model, X, scaler, None).T))
        raw["rf_single"] = {
            name: _predict_raw(
                joblib.load(model_path(root, "rf_single", horizon, name)), X, scaler, name
            )
            for name in names
        }
        for kind in ("ridge", "lasso", "svr"):
            paths = (
                [regression_path(root, kind, horizon, name) for name in names]
                if kind == "svr" else [regression_path(root, kind, horizon)]
            )
            values = predict_concentration([joblib.load(p) for p in paths], X_scaled, scaler)
            raw[kind] = dict(zip(names, values.T))
        raw[RF_OLD] = {}
        for name in names:
            choice = choices[horizon, name]
            baseline = samples[KEYS].merge(
                references.loc[
                    references.model.eq(choice["baseline"])
                    & references.horizon.eq(horizon) & references.pollutant.eq(name)
                ],
                on=KEYS, how="left", validate="one_to_one",
            ).y_pred.to_numpy()
            weight = choice["forest_weight"]
            raw[RF_OLD][name] = weight * raw[choice["forest"]][name] + (1 - weight) * baseline
        parts.extend(_long_rows(samples, horizon, kind, values) for kind, values in raw.items())
    return pd.concat(parts, ignore_index=True)


def predict_pm25_candidates(root: Path, samples: pd.DataFrame) -> pd.DataFrame:
    """RF mới, nền 24 giờ của chính nó và đối chứng 28 ngày, dựng như PR #8."""
    inputs = pd.read_parquet(root / "data" / "processed" / "inputs.parquet")
    history = history_for_samples(inputs, samples)
    predictors = {
        h: joblib.load(root / "models" / f"pm25_issue6_{h}h.joblib") for h in PM25_HORIZONS
    }
    # PR #8 dùng nền có chu kỳ giờ, học trên Train, làm dự phòng 28 ngày ở cả hai mốc.
    fallback = predictors[6].forest.baseline
    if not fallback.cycle.any():
        raise ValueError("Nền dự phòng của đối chứng 28 ngày phải có chu kỳ giờ")
    parts = []
    for horizon, predictor in predictors.items():
        base_log = predictor.forest.baseline.predict(samples, history, horizon)
        long_log = long_history_baseline(
            inputs, samples, horizon, fallback.predict(samples, history, horizon)
        )
        low, high = predictor.predict_interval(samples, history)
        for model, values in (
            (RF_NEW, predictor.predict(samples, history)),
            (BASE_24H, np.maximum(0, np.expm1(base_log))),
            (LONG_28D, np.maximum(0, np.expm1(long_log))),
        ):
            rows = _long_rows(samples, horizon, model, {"pm25": values})
            if model == RF_NEW:
                rows = rows.assign(low=low, high=high)
            parts.append(rows)
    return pd.concat(parts, ignore_index=True)


def add_frozen_intervals(frame: pd.DataFrame, widths: pd.DataFrame) -> pd.DataFrame:
    """Gắn khoảng 80% bằng độ rộng đã hiệu chỉnh trên Validation 2021."""
    result = frame.merge(
        widths, on=["model", "horizon", "pollutant"], how="left", validate="many_to_one"
    )
    if result.width.isna().any():
        raise ValueError("Thiếu độ rộng khoảng đã hiệu chỉnh")
    result["low"] = (result.y_pred - result.width).clip(lower=0)
    result["high"] = result.y_pred + result.width
    return result.drop(columns="width")


def score(frame: pd.DataFrame) -> pd.DataFrame:
    """Chấm từng trạm và dòng gộp (trạm 0) trực tiếp từ từng dự báo."""
    rows = []
    both = pd.concat([frame, frame.assign(station=ALL_STATIONS)], ignore_index=True)
    names = ["split", "model", "pollutant", "horizon", "station"]
    for key, part in both.groupby(names, sort=True):
        covered = part[["low", "high"]].notna().all().all()
        rows.append({
            **dict(zip(names, key)), "n": len(part),
            **regression_metrics(part.y_true, part.y_pred),
            "coverage": interval_coverage(part.y_true, part.low, part.high)
            if covered else np.nan,
            "truth_mean": part.y_true.mean(), "truth_std": part.y_true.std(ddof=0),
        })
    table = pd.DataFrame(rows).rename(columns={"split": "period"})
    return table.assign(period=table.period.map(PERIOD_LABELS))


def compare_periods(scores: pd.DataFrame) -> pd.DataFrame:
    """Chênh lệch 2022 trừ 2021; dòng gộp có thêm MAE 2022 theo tỷ trọng trạm 2021."""
    keys = ["model", "pollutant", "horizon", "station"]
    values = ["n", "mae", "rmse", "r2", "coverage", "truth_mean", "truth_std"]
    old, new = (
        scores.loc[scores.period.eq(p), [*keys, *values]] for p in ("2021", "2022")
    )
    result = old.merge(new, on=keys, suffixes=("_2021", "_2022"), validate="one_to_one")
    for name in ("mae", "rmse"):
        result[f"{name}_change"] = result[f"{name}_2022"] - result[f"{name}_2021"]
        result[f"{name}_change_pct"] = 100 * result[f"{name}_change"] / result[f"{name}_2021"]
    result["r2_change"] = result.r2_2022 - result.r2_2021
    stations = result.loc[result.station.ne(ALL_STATIONS)]
    weighted = (
        stations.assign(part=stations.mae_2022 * stations.n_2021)
        .groupby(keys[:3])[["part", "n_2021"]].sum()
    )
    weighted = (weighted.part / weighted.n_2021).rename("mae_2022_at_2021_mix").reset_index()
    weighted["station"] = ALL_STATIONS
    return result.merge(weighted, on=keys, how="left", validate="one_to_one")


def score_high(frame: pd.DataFrame, quantile: float = HIGH_QUANTILE) -> pd.DataFrame:
    """Chấm các giờ có nhãn đạt hoặc vượt phân vị, cùng mẫu cho mọi phương án."""
    rows = []
    for (split, horizon), group in frame.groupby(["split", "horizon"]):
        labels = group.drop_duplicates(KEYS)
        threshold = float(labels.y_true.quantile(quantile))
        high = group.loc[group.y_true.ge(threshold)]
        for model, part in high.groupby("model"):
            error = part.y_pred - part.y_true
            rows.append({
                "period": PERIOD_LABELS[split], "horizon": horizon, "model": model,
                "threshold": threshold, "n": len(part), "mae": error.abs().mean(),
                "n_under": int(error.lt(0).sum()), "under_share": error.lt(0).mean(),
                "mean_error": error.mean(),
                **{f"n_station_{s}": int(part.station.eq(s).sum()) for s in TEMPORAL_STATIONS},
            })
    return pd.DataFrame(rows)


def daily_gain(frame: pd.DataFrame, draws: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Khoảng 95% mức giảm sai số của RF mới, lấy lại mẫu theo ngày phát."""
    rows = []
    for (split, horizon), group in frame.groupby(["split", "horizon"]):
        high_from = group.drop_duplicates(KEYS).y_true.quantile(HIGH_QUANTILE)
        wide = group.pivot(index=[*KEYS, "y_true"], columns="model", values="y_pred").reset_index()
        day = wide.issued_at.dt.tz_convert("Asia/Ho_Chi_Minh").dt.date
        is_high = wide.y_true.ge(high_from)
        for reference in (RF_OLD, BASE_24H, LONG_28D):
            error = pd.DataFrame({
                "n": 1.0, "high_n": is_high.astype(float),
                "old_abs": (wide[reference] - wide.y_true).abs(),
                "new_abs": (wide[RF_NEW] - wide.y_true).abs(),
            })
            error["old_sq"], error["new_sq"] = error.old_abs**2, error.new_abs**2
            error["old_high"] = error.old_abs * is_high
            error["new_high"] = error.new_abs * is_high
            daily = error.groupby(day).sum()
            # Dòng đầu là toàn mẫu, các dòng sau là bootstrap theo ngày.
            picks = np.random.default_rng(seed).integers(0, len(daily), (draws, len(daily)))
            totals = np.vstack([daily.sum().to_numpy(), daily.to_numpy()[picks].sum(axis=1)])
            t = pd.DataFrame(totals, columns=daily.columns)
            gains = {
                "mae": (t.old_abs - t.new_abs) / t.n,
                "rmse": np.sqrt(t.old_sq / t.n) - np.sqrt(t.new_sq / t.n),
                "mae_high": (t.old_high - t.new_high) / t.high_n.where(t.high_n > 0),
            }
            for metric, gain in gains.items():
                rows.append({
                    "period": PERIOD_LABELS[split], "horizon": horizon,
                    "reference": reference, "metric": metric, "gain": gain.iloc[0],
                    "ci_low": gain.iloc[1:].quantile(0.025),
                    "ci_high": gain.iloc[1:].quantile(0.975), "n_days": len(daily),
                })
    return pd.DataFrame(rows)


def _check_stored(
    name: str, stored: pd.DataFrame, reproduced: pd.DataFrame, truth: pd.DataFrame, models: tuple,
) -> None:
    """So từng dự báo với file cục bộ, kể cả khi các dòng có thứ tự khác nhau."""
    stored = stored.loc[stored.split.eq(PERIOD_2021), COLUMNS]
    try:
        check_forecasts(stored, truth, models)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    joined = reproduced.merge(
        stored, on=[*ROW_KEYS, "model"], how="outer", validate="one_to_one",
        suffixes=("", "_stored"), indicator=True,
    )
    if joined._merge.ne("both").any():
        raise ValueError(f"{name}: thiếu hoặc thừa khóa khi tái lập")
    if not np.allclose(joined.y_true, joined.y_true_stored, rtol=0, atol=1e-9):
        raise ValueError(f"{name}: nhãn không khớp khi tái lập")
    if not np.allclose(joined.y_pred, joined.y_pred_stored, rtol=0, atol=1e-6):
        raise ValueError(f"Model đã lưu không tái tạo được {name}")


def _check_scores(model: str, horizon: int, actual: np.ndarray, expected: np.ndarray) -> None:
    """Chỉ cho phép RF huấn luyện lại lệch nhẹ so với bảng công bố."""
    if np.allclose(actual, expected, rtol=0, atol=1e-6):
        return
    delta = np.abs(actual - expected)
    message = f"{model} +{horizon}h lệch bảng PR #8 (MAE, RMSE, R²): {delta}"
    if model != RF_NEW or not np.allclose(actual, expected, rtol=0, atol=RF_SCORE_ATOL):
        raise ValueError(message)
    warnings.warn(message, stacklevel=2)


def _check_reproduced(
    root: Path, saved: pd.DataFrame, candidates: pd.DataFrame, truth: pd.DataFrame,
) -> None:
    """So với dự báo cục bộ từng dòng và bảng Test sáu trạm đã công bố ở PR #8."""
    processed = root / "data" / "processed"
    for name, models in STORED_MODELS.items():
        _check_stored(
            name, pd.read_parquet(processed / f"{name}.parquet"),
            saved.loc[saved.model.isin(models)], truth, models,
        )

    published = pd.read_csv(root / "reports" / "issue6_test.csv")
    config = json.loads((root / "reports" / "issue6_config.json").read_text(encoding="utf-8"))
    chosen = {c["horizon"]: c["model"] for c in config["choices_before_test"]}
    local = pd.read_parquet(processed / "issue6_test_predictions.parquet")
    for horizon in PM25_HORIZONS:
        names = {chosen[horizon]: RF_NEW, "issue6_baseline": BASE_24H, "long_history_28d": LONG_28D}
        stored = local.loc[
            local.pollutant.eq("pm25") & local.horizon.eq(horizon) & local.model.isin(names)
        ].copy()
        stored["model"] = stored.model.map(names)
        part = candidates.loc[candidates.horizon.eq(horizon)]
        _check_stored(
            f"issue6_test_predictions +{horizon}h", stored, part,
            truth.loc[truth.pollutant.eq("pm25") & truth.horizon.eq(horizon)], tuple(names.values()),
        )
        for name, model in names.items():
            rows = part.loc[part.model.eq(model)]
            expected = published.loc[
                published.section.eq("test") & published.model.eq(name) & published.horizon.eq(horizon)
                & published.pollutant.eq("pm25") & published.n.eq(len(rows)), ["mae", "rmse", "r2"],
            ]
            if len(expected) != 1:
                raise ValueError(f"{name} +{horizon}h thiếu hoặc trùng điểm Test trong bảng PR #8")
            metrics = regression_metrics(rows.y_true, rows.y_pred)
            actual = np.array([metrics[key] for key in expected.columns])
            _check_scores(model, horizon, actual, expected.iloc[0].to_numpy())


def load_periods(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trả mẫu hai kỳ trên bốn trạm, mẫu Test 2021 sáu trạm và ba dự báo của Quân."""
    processed = root / "data" / "processed"
    samples, _, _ = load_dataset(processed)
    full_test = samples.loc[samples.split.eq(PERIOD_2021)].reset_index(drop=True)
    later = pd.read_parquet(processed / "temporal_test.parquet")
    both = pd.concat([
        full_test.loc[full_test.station.isin(TEMPORAL_STATIONS)], later,
    ], ignore_index=True)
    for split, expected in SAMPLE_COUNTS.items():
        if both.loc[both.split.eq(split)].station.value_counts().to_dict() != expected:
            raise ValueError(f"Số mẫu bốn trạm của {split} không khớp quy ước")
    references = pd.concat([
        pd.read_parquet(processed / "quan_test.parquet").assign(split=PERIOD_2021),
        pd.read_parquet(processed / "quan_temporal_test.parquet").assign(split=PERIOD_2022),
    ], ignore_index=True)
    references = references.loc[references.model.isin(REFERENCES), COLUMNS].copy()
    linear = references.model.eq("linear")
    references.loc[linear, "y_pred"] = references.loc[linear, "y_pred"].clip(lower=0)
    return both, full_test, references


def run(root: Path) -> None:
    samples, full_test, references = load_periods(root)
    baselines = references.loc[references.split.eq(PERIOD_2021) & references.model.ne("linear")]
    saved = pd.concat([predict_saved_models(root, full_test, references), baselines], ignore_index=True)
    _check_reproduced(root, saved, predict_pm25_candidates(root, full_test), truth_table(full_test))

    truth = truth_table(samples)
    frame = pd.concat([
        predict_saved_models(root, samples, references),
        references.loc[references.station.isin(TEMPORAL_STATIONS)],
    ], ignore_index=True)
    check_forecasts(frame, truth, tuple(MODELS))
    frame = add_frozen_intervals(frame, pd.read_csv(root / "reports" / "intervals.csv"))
    scores = score(frame)

    def pm25_only(table: pd.DataFrame) -> pd.DataFrame:
        return table.loc[table.pollutant.eq("pm25") & table.horizon.isin(PM25_HORIZONS)]

    pm25 = pd.concat([
        pm25_only(frame.loc[frame.model.eq(RF_OLD)]), predict_pm25_candidates(root, samples),
    ], ignore_index=True)
    check_forecasts(pm25, pm25_only(truth), PM25_MODELS)

    output = root / "reports" / "temporal"
    output.mkdir(parents=True, exist_ok=True)
    pm25_scores = score(pm25)
    for name, table in {
        "metrics": scores,
        "changes": compare_periods(scores),
        "pm25_metrics": pm25_scores,
        "pm25_changes": compare_periods(pm25_scores),
        "pm25_high": score_high(pm25),
        "pm25_uncertainty": daily_gain(pm25),
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.6f")
    pd.concat([frame, pm25.loc[pm25.model.ne(RF_OLD)]], ignore_index=True).to_parquet(
        root / "data" / "processed" / "temporal_predictions.parquet", index=False
    )
    files = sorted((root / "models").glob("*.joblib")) + [root / "models" / "linear.json"]
    manifest = {
        "rf_new_commit": RF_NEW_COMMIT,
        "scikit_learn": sklearn.__version__,
        "stations": TEMPORAL_STATIONS,
        "samples": {PERIOD_LABELS[k]: sum(v.values()) for k, v in SAMPLE_COUNTS.items()},
        "forecasts_per_model": {
            PERIOD_LABELS[k]: int(v) for k, v in
            frame.loc[frame.model.eq(RF_OLD)].split.value_counts().items()
        },
        "high_quantile": HIGH_QUANTILE,
        "model_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(pm25_scores.loc[pm25_scores.station.eq(ALL_STATIONS)].to_string(index=False))


if __name__ == "__main__":
    run(Path.cwd())
