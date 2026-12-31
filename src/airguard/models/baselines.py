"""Mô hình cơ sở: giữ số hiện tại, số cùng giờ và Linear Regression. Phụ trách: thành viên 1."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from airguard.config import HORIZONS, PERSISTENCE, POLLUTANTS
from airguard.data.anomalies import mask_faulty
from airguard.data.load import KEYS, validate_keys

if TYPE_CHECKING:
    from sklearn.linear_model import LinearRegression


FORECAST_KEYS = ["station", "issued_at", "horizon", "pollutant"]
RESULT_COLUMNS = [*FORECAST_KEYS, "model", "y_pred", "source_time"]


def _issue_rows(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Giữ đủ khóa kể cả khi thiếu số đo hoặc chưa có lịch sử."""
    if not horizons or len(set(horizons)) != len(horizons) or any(
        type(h) is not int or not 1 <= h <= 24 for h in horizons
    ):
        raise ValueError("Các mốc phải là số giờ nguyên khác nhau trong khoảng 1–24")
    validate_keys(obs)
    current = obs.melt(
        id_vars=KEYS, value_vars=list(POLLUTANTS), var_name="pollutant", value_name="current"
    ).rename(columns={"time": "issued_at"})
    return current.merge(pd.DataFrame({"horizon": horizons}), how="cross")


def persistence_forecast(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Dùng số đo tại giờ phát cho mọi mốc, kể cả khi đang chờ kiểm tra."""
    rows = _issue_rows(obs, horizons)
    rows["model"] = PERSISTENCE
    rows["y_pred"] = rows.current
    rows["source_time"] = rows.issued_at.where(rows.current.notna())
    return rows[RESULT_COLUMNS]


def same_hour_forecast(obs: pd.DataFrame, horizons: tuple[int, ...]) -> pd.DataFrame:
    """Tìm số đo hợp lệ gần nhất cùng giờ đích, cùng trạm và cùng chất."""
    rows = _issue_rows(obs, horizons)
    # Chỉ loại ô nghi lỗi khi tìm lịch sử. Cờ tại giờ phát có thể cần t+1.
    flagged = obs if "anomaly" in obs else obs.assign(anomaly="")
    history = mask_faulty(flagged).melt(
        id_vars=KEYS, value_vars=list(POLLUTANTS), var_name="pollutant", value_name="y_pred"
    ).rename(columns={"time": "source_time"}).dropna(subset=["y_pred"])
    history["hour"] = history.source_time.dt.hour

    # Tìm ngược từ t+h-24h. Khóa hour cho phép lùi trọn ngày qua các giờ trống.
    rows["cutoff"] = rows.issued_at + pd.to_timedelta(rows.horizon - 24, unit="h")
    rows["hour"] = rows.cutoff.dt.hour
    rows["position"] = rows.index
    result = pd.merge_asof(
        rows.sort_values("cutoff"), history.sort_values("source_time"),
        left_on="cutoff", right_on="source_time",
        by=["station", "pollutant", "hour"], direction="backward",
    )
    current = result.horizon.eq(24) & result.current.notna()
    result.loc[current, "y_pred"] = result.loc[current, "current"]
    result.loc[current, "source_time"] = result.loc[current, "issued_at"]
    result["model"] = "same_hour"
    return result.sort_values("position", ignore_index=True)[RESULT_COLUMNS]


def fit_linear_regression(X_train: pd.DataFrame, y_train: pd.DataFrame) -> LinearRegression:
    """Huấn luyện Linear Regression đa đầu ra trên tập Train đã chuẩn hóa.

    Vào: đặc trưng và nhãn của Train. Ra: model đã fit. Không điền nhãn thiếu.
    """
    from sklearn.linear_model import LinearRegression

    if not X_train.index.equals(y_train.index):
        raise ValueError("X và Y phải có cùng chỉ mục và thứ tự dòng")
    if y_train.ndim != 2 or y_train.shape[1] != len(POLLUTANTS):
        raise ValueError("Cần đủ ba cột nhãn cho cùng một mốc")
    return LinearRegression(fit_intercept=True).fit(X_train, y_train)


def run(root: Path) -> None:
    """Lưu dự báo chưa lọc và thống kê độ phủ để chọn mẫu chung ở bước chia tập."""
    processed = root / "data" / "processed"
    obs = pd.read_parquet(processed / "observations.parquet")
    flags = pd.read_parquet(
        processed / "labels.parquet", columns=[*KEYS, *(f"fault_{p}" for p in POLLUTANTS)]
    )
    joined = obs.merge(flags, on=KEYS, validate="one_to_one", how="inner")
    if len(joined) != len(obs) or len(joined) != len(flags):
        raise ValueError("Khóa trạm và giờ của observations và labels không khớp")

    persistence = persistence_forecast(joined, HORIZONS)
    same = same_hour_forecast(joined, HORIZONS)
    if not persistence[FORECAST_KEYS].equals(same[FORECAST_KEYS]):
        raise ValueError("Hai baseline có khóa dự báo khác nhau")
    predictions = pd.concat([persistence, same], ignore_index=True)
    predictions.to_parquet(processed / "baselines.parquet", index=False)

    # Đếm theo giờ phát, không đếm một giờ chín lần cho các mốc và chất.
    first_choice = same.issued_at + pd.to_timedelta(same.horizon - 24, unit="h")
    rows = same[["station", "issued_at"]].assign(
        persistence_complete=persistence.y_pred.notna(),
        same_hour_complete=same.y_pred.notna(),
        uses_older_day=same.source_time.lt(first_choice),
    )
    hours = rows.groupby(["station", "issued_at"]).agg(
        persistence_complete=("persistence_complete", "all"),
        same_hour_complete=("same_hour_complete", "all"),
        uses_older_day=("uses_older_day", "any"),
    )
    hours["both_complete"] = hours.persistence_complete & hours.same_hour_complete
    hours["hours"] = 1
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    hours.groupby(level="station").sum().to_csv(reports / "baseline_coverage.csv")
    print(f"{len(hours):,} giờ theo trạm, {hours.both_complete.sum():,} giờ đủ cả hai baseline.")


if __name__ == "__main__":
    run(Path.cwd())
