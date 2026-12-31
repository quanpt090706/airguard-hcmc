"""Huấn luyện hồi quy trên Train và xuất ba dự báo đối chiếu theo tập."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from airguard.config import HORIZONS, PERSISTENCE, POLLUTANTS
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.features.split import BASELINES, KEYS, load_dataset, truth_table
from airguard.models.baselines import FORECAST_KEYS, fit_linear_regression

COLUMNS = [*FORECAST_KEYS, "model", "y_true", "y_pred"]


def predict_linear(features: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Suy luận trực tiếp từ hệ số và bộ chuẩn hóa lưu trong linear.json."""
    x = bundle["scalers"]["X"]
    if x["columns"] != FEATURE_COLUMNS:
        raise ValueError("Thứ tự đặc trưng của mô hình đã thay đổi")
    scaled = (features[FEATURE_COLUMNS].to_numpy() - x["mean"]) / x["scale"]
    predicted = pd.DataFrame(index=features.index)
    for h in HORIZONS:
        y = bundle["scalers"][f"Y_{h}h"]
        if y["columns"] != target_columns((h,)):
            raise ValueError("Thứ tự nhãn của mô hình đã thay đổi")
        model = bundle["models"][f"{h}h"]
        z = scaled @ np.asarray(model["coef"]).T + model["intercept"]
        predicted[y["columns"]] = z * y["scale"] + y["mean"]
    return predicted


def handoff_table(
    rows: pd.DataFrame, predicted: pd.DataFrame, baselines: pd.DataFrame
) -> pd.DataFrame:
    """Ghép theo khóa chung và giữ nguyên đơn vị µg/m³ cho cả ba mô hình."""
    if not rows.index.equals(predicted.index):
        raise ValueError("Dự báo hồi quy không khớp chỉ mục mẫu")
    truth = truth_table(rows).drop(columns="split")
    parts = []
    for name in BASELINES:
        values = baselines.loc[baselines.model.eq(name), [*FORECAST_KEYS, "y_pred"]]
        joined = truth.merge(values, on=FORECAST_KEYS, how="left", validate="one_to_one")
        parts.append(joined.assign(model=name))
    linear = rows[[*KEYS, "split"]].join(predicted[target_columns()])
    values = truth_table(linear).rename(columns={"y_true": "y_pred"})
    joined = truth.merge(values, on=FORECAST_KEYS, how="left", validate="one_to_one")
    parts.append(joined.assign(model="linear"))
    result = pd.concat(parts, ignore_index=True)[COLUMNS]
    if result.empty or not np.isfinite(result[["y_true", "y_pred"]].to_numpy(dtype=float)).all():
        raise ValueError("Thiếu nhãn hoặc dự báo trên tập mẫu chung")

    current = rows.melt(id_vars=KEYS, value_vars=list(POLLUTANTS),
                        var_name="pollutant", value_name="baseline")
    compared = result.loc[result.model.eq(PERSISTENCE)].merge(
        current, on=[*KEYS, "pollutant"], validate="many_to_one"
    )
    if not np.array_equal(compared.baseline, compared.y_pred):
        raise ValueError("Persistence không khớp số đo tại giờ phát")
    return result.sort_values([*FORECAST_KEYS, "model"], ignore_index=True)


def _fit(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    sx: StandardScaler,
    sy: dict[int, StandardScaler],
    metadata: dict,
) -> tuple[dict, pd.DataFrame]:
    """Chỉ fit trên Train. Giữ dự báo sklearn để kiểm tra sau khi nạp JSON."""
    X = sx.transform(train[FEATURE_COLUMNS])
    X_val = sx.transform(validation[FEATURE_COLUMNS])
    reference = pd.DataFrame(index=validation.index)
    models = {}
    for h in HORIZONS:
        columns = target_columns((h,))
        Y = sy[h].transform(train[columns])
        start = perf_counter()
        model = fit_linear_regression(X, Y)
        elapsed = perf_counter() - start
        reference[columns] = sy[h].inverse_transform(model.predict(X_val))
        models[f"{h}h"] = {
            "params": model.get_params(), "fit_seconds": elapsed, "rank": int(model.rank_),
            "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
        }
    return {**metadata, "sklearn_version": sklearn.__version__, "models": models}, reference


def _validation_summary(table: pd.DataFrame) -> pd.DataFrame:
    error = table.y_pred - table.y_true
    scored = table.assign(abs_error=error.abs(), squared_error=error**2,
                          negative=table.y_pred.lt(0))
    summary = scored.groupby(["model", "horizon", "pollutant"], as_index=False).agg(
        n=("y_pred", "size"), mae=("abs_error", "mean"), mse=("squared_error", "mean"),
        negative_predictions=("negative", "sum"),
    )
    summary["rmse"] = np.sqrt(summary.pop("mse"))
    return summary


def run(root: Path, *, test: bool = False) -> None:
    """Mặc định xuất Validation. Chế độ Test chỉ sử dụng mô hình đã lưu."""
    directory = root / "data" / "processed"
    artifact = root / "models" / "linear.json"
    samples, sx, sy = load_dataset(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    split = "test" if test else "validation"
    rows = samples.loc[samples.split.eq(split)]
    if test:
        bundle = json.loads(artifact.read_text(encoding="utf-8"))
        if any(bundle[k] != v for k, v in metadata.items()):
            raise ValueError("Dữ liệu đã đổi cấu hình từ lần chạy Validation")
        predicted = predict_linear(rows, bundle)
    else:
        train = samples.loc[samples.split.eq("train")]
        bundle, reference = _fit(train, rows, sx, sy, metadata)
        predicted = predict_linear(rows, bundle)

    baselines = pd.read_parquet(
        directory / "baselines.parquet", columns=[*FORECAST_KEYS, "model", "y_pred"]
    )
    output = handoff_table(rows, predicted, baselines)
    if test:
        # Tạo lại cả hai tập từ cùng artifact, kể cả khi file Validation cũ đã đổi.
        future = samples.loc[samples.split.isin(["validation", "test"])]
        forecast = future[[*KEYS, "split"]].join(predict_linear(future, bundle))
        values = truth_table(forecast).rename(columns={"y_true": "y_pred"})
        shared = truth_table(future).merge(
            values, on=[*FORECAST_KEYS, "split"], validate="one_to_one"
        )
        if not np.isfinite(shared[["y_true", "y_pred"]].to_numpy()).all():
            raise ValueError("Dự báo Linear hoặc nhãn không hữu hạn")
        shared["model"] = "linear"
        shared["y_pred"] = shared.y_pred.clip(lower=0)
        shared[[*FORECAST_KEYS, "split", "model", "y_true", "y_pred"]].to_parquet(
            directory / "linear_predictions.parquet", index=False
        )
    else:
        artifact.parent.mkdir(exist_ok=True)
        artifact.write_text(json.dumps(bundle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        reloaded = json.loads(artifact.read_text(encoding="utf-8"))
        np.testing.assert_allclose(predict_linear(rows, reloaded), reference, atol=1e-10, rtol=1e-10)
        reports = root / "reports"
        reports.mkdir(exist_ok=True)
        _validation_summary(output).to_csv(reports / "linear_validation.csv", index=False)
    path = directory / f"quan_{split}.parquet"
    output.to_parquet(path, index=False)
    print(f"{path.name} · {len(rows):,} mẫu, {len(output):,} dòng dự báo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="Xuất Test từ linear.json đã chốt")
    run(Path.cwd(), test=parser.parse_args().test)
