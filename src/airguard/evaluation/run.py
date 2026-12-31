"""Kiểm tra, chấm điểm và lưu dự báo chung của cả nhóm."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from airguard.evaluation.combine import check_same_keys, load_predictions
from airguard.evaluation.intervals import add_intervals
from airguard.evaluation.metrics import build_metrics_table, error_by_hour
from airguard.features.split import truth_table
from airguard.models.train_trees import BLEND_SELECTION_END

FORECAST_COLUMNS = [
    "issued_at", "horizon", "pollutant", "value", "low", "high", "baseline",
]
EXPECTED_COUNTS = {"train": 4517, "validation": 2676, "test": 3609}
KEYS = ["station", "issued_at", "horizon", "pollutant", "split"]


def _check_sample_counts(samples: pd.DataFrame) -> None:
    """Dừng sớm nếu các file dùng bộ chia khác với dữ liệu chung."""
    actual = samples.split.value_counts().to_dict()
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Số mẫu không khớp: {actual}, cần {EXPECTED_COUNTS}")


def _check_validation_parts(samples: pd.DataFrame) -> None:
    """Giữ nguyên số mẫu chọn model và hiệu chỉnh khoảng đã thống nhất."""
    validation = samples.loc[samples.split.eq("validation")]
    selection = validation.issued_at + pd.Timedelta(hours=24) < BLEND_SELECTION_END
    calibration = validation.issued_at >= BLEND_SELECTION_END
    if int(selection.sum()) != 1151 or int(calibration.sum()) != 1384:
        raise ValueError("Validation cần 1151 mẫu chọn và 1384 mẫu hiệu chỉnh")


def _forecast_export(predictions: pd.DataFrame) -> pd.DataFrame:
    """Chọn RF kết hợp Test và ghép baseline persistence theo khóa."""
    keys = ["station", "issued_at", "horizon", "pollutant"]
    blend = predictions.loc[
        predictions.model.eq("rf_blend") & predictions.split.eq("test"),
        [*keys, "y_pred", "low", "high"],
    ].rename(columns={"y_pred": "value"})
    baseline = predictions.loc[
        predictions.model.eq("persistence") & predictions.split.eq("test"),
        [*keys, "y_pred"],
    ].rename(columns={"y_pred": "baseline"})
    result = blend.merge(baseline, on=keys, how="left", validate="one_to_one")
    if len(result) != 32481 or result.baseline.isna().any():
        raise ValueError("Bảng dự báo phải có 32481 dòng và đủ persistence")
    return result[["station", *FORECAST_COLUMNS]]


def run(root: Path) -> None:
    """Đọc dữ liệu, kiểm tra, tính chỉ số rồi lưu bốn báo cáo."""
    processed = root / "data" / "processed"
    samples = pd.read_parquet(processed / "samples.parquet")
    _check_sample_counts(samples)
    _check_validation_parts(samples)
    truth = truth_table(samples.loc[samples.split.isin(["validation", "test"])])
    predictions = load_predictions(processed)
    check_same_keys(predictions, truth)
    predictions, widths = add_intervals(predictions)
    metrics = build_metrics_table(predictions)
    hourly = error_by_hour(predictions)
    exports = _forecast_export(predictions)

    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    exports.to_parquet(reports / "predictions.parquet", index=False)
    metrics.to_csv(reports / "metrics.csv", index=False)
    widths.to_csv(reports / "intervals.csv", index=False)
    hourly.to_csv(reports / "error_by_hour.csv", index=False)


if __name__ == "__main__":
    run(Path.cwd())
