"""Kiểm tra chấm điểm hai kỳ bằng bảng nhỏ tự tạo."""

import numpy as np
import pandas as pd
import pytest

from airguard.evaluation.temporal import (
    BASE_24H, LONG_28D, RF_NEW, RF_OLD, _check_scores, _check_stored, add_frozen_intervals, check_forecasts,
    compare_periods, daily_gain, score, score_high,
)


def _frame(model="m", shift=1.0, n=20):
    """Hai kỳ, hai trạm có mức nền khác nhau; dự báo lệch đều `shift`."""
    parts = []
    for split, start in (("test", "2021-06-01"), ("temporal_test", "2022-04-01")):
        for station in (2, 3):
            times = pd.date_range(start, periods=n, freq="6h", tz="Asia/Ho_Chi_Minh")
            truth = np.arange(n, dtype=float) + 100 * (station == 3)
            parts.append(pd.DataFrame({
                "station": station, "issued_at": times, "horizon": 6, "pollutant": "pm25",
                "split": split, "model": model, "y_true": truth, "y_pred": truth + shift,
            }))
    return pd.concat(parts, ignore_index=True)


def _truth(frame):
    return frame.drop(columns=["model", "y_pred"])


def test_check_accepts_complete_forecasts():
    frame = _frame()
    check_forecasts(frame, _truth(frame), ("m",))


@pytest.mark.parametrize("damage, message", [
    (lambda f: f.iloc[1:], "thiếu hoặc thừa"),
    (lambda f: pd.concat([f, f.iloc[:1]]), "trùng khóa"),
    (lambda f: f.assign(y_true=f.y_true + 1), "nhãn không khớp"),
    (lambda f: f.assign(y_pred=np.nan), "không hữu hạn"),
    (lambda f: f.assign(model="other"), "Sai tập model"),
])
def test_check_rejects_damaged_forecasts(damage, message):
    frame = _frame()
    with pytest.raises(ValueError, match=message):
        check_forecasts(damage(frame), _truth(frame), ("m",))


def test_stored_matches_by_key_only_on_test():
    stored = pd.concat([_frame("ridge"), _frame("svr")], ignore_index=True)
    truth = _truth(_frame().query("split == 'test'"))
    test = stored.query("split == 'test'").iloc[::-1]
    _check_stored("regression_predictions", stored, test, truth, ("ridge", "svr"))


@pytest.mark.parametrize("damage, message", [
    (lambda f: f.iloc[:1].assign(y_true=9999), "Sai tập model"),
    (lambda f: f.assign(model=pd.NA), "Tên model trống"),
    (lambda f: f.iloc[1:], "thiếu hoặc thừa"),
    (lambda f: pd.concat([f, f.iloc[:1]]), "trùng khóa"),
    (lambda f: f.assign(y_true=9999), "nhãn không khớp"),
    (lambda f: f.assign(y_pred=np.inf), "không hữu hạn"),
    (lambda f: f.assign(y_pred=f.y_pred + 0.001), "không tái tạo"),
])
def test_stored_rejects_incomplete_or_incorrect_reference(damage, message):
    stored = pd.concat([_frame("ridge"), _frame("svr")], ignore_index=True)
    truth = _truth(_frame().query("split == 'test'"))
    test = stored.query("split == 'test'")
    with pytest.raises(ValueError, match=message):
        _check_stored("regression_predictions", damage(test), test, truth, ("ridge", "svr"))


def test_reproduction_must_cover_reference_even_when_all_remaining_predictions_match():
    stored = _frame("tree_multi").query("split == 'test'")
    with pytest.raises(ValueError, match="thiếu hoặc thừa"):
        _check_stored("tree_predictions", stored, stored.iloc[1:], _truth(stored), ("tree_multi",))


def test_published_scores_only_allow_small_rf_drift_with_warning():
    published = np.array([5.602737, 9.058808, 0.013921])
    rerun = np.array([5.603723, 9.058177, 0.014059])
    _check_scores(RF_NEW, 6, published, published)
    with pytest.warns(UserWarning, match="lệch bảng PR #8"):
        _check_scores(RF_NEW, 6, rerun, published)
    with pytest.raises(ValueError, match="lệch bảng PR #8"):
        _check_scores(BASE_24H, 6, rerun, published)
    for delta in ([0.003, 0, 0], [0, 0.003, 0], [0, 0, 0.0006]):
        with pytest.raises(ValueError, match="lệch bảng PR #8"):
            _check_scores(RF_NEW, 6, published + delta, published)


def test_pooled_r2_comes_from_forecasts_not_station_average():
    table = score(_frame(shift=3.0).assign(low=np.nan, high=np.nan))
    table = table.loc[table.period.eq("2021")].set_index("station")
    assert table.loc[0, "n"] == 40
    assert table.loc[0, "r2"] > table.loc[[2, 3], "r2"].mean() + 0.1
    assert np.isnan(table.loc[0, "coverage"])


def test_frozen_interval_is_clipped_and_scored():
    widths = pd.DataFrame({"model": ["m"], "horizon": [6], "pollutant": ["pm25"], "width": [2.0]})
    frame = add_frozen_intervals(_frame(shift=1.0), widths)
    assert frame.low.min() == 0
    assert score(frame).coverage.eq(1).all()
    with pytest.raises(ValueError, match="độ rộng"):
        add_frozen_intervals(_frame(model="x"), widths)


def test_station_mix_is_removed_from_pooled_change():
    frame = _frame()
    frame.loc[frame.station.eq(3), "y_pred"] += 9
    # Kỳ 2022 chỉ đổi tỷ trọng trạm, sai số từng trạm giữ nguyên.
    dropped = frame.split.eq("temporal_test") & frame.station.eq(2) & frame.y_true.ge(5)
    table = compare_periods(score(frame.loc[~dropped].assign(low=np.nan, high=np.nan)))
    pooled = table.loc[table.station.eq(0)].iloc[0]
    assert pooled.mae_2022 > pooled.mae_2021
    assert pooled.mae_2022_at_2021_mix == pytest.approx(pooled.mae_2021)


def _candidates():
    return pd.concat([
        _frame(RF_OLD, -2.0), _frame(RF_NEW, -3.0), _frame(BASE_24H, 1.0), _frame(LONG_28D, 0.0),
    ], ignore_index=True)


def test_high_group_uses_same_inclusive_threshold():
    table = score_high(_candidates())
    first = table.loc[table.period.eq("2021")].set_index("model")
    labels = pd.Series([*range(20), *range(100, 120)], dtype=float)
    assert first.threshold.nunique() == 1
    assert first.n.eq(labels.ge(labels.quantile(0.95)).sum()).all()
    assert first.loc[RF_NEW, "mae"] == pytest.approx(3)
    assert first.loc[RF_NEW, "n_under"] == first.loc[RF_NEW, "n"]
    assert first.loc[[BASE_24H, LONG_28D], "n_under"].eq(0).all()


def test_daily_gain_sign():
    table = daily_gain(_candidates(), draws=50)
    gain = table.loc[table.period.eq("2022")].set_index(["reference", "metric"]).gain
    assert gain[RF_OLD, "mae"] == pytest.approx(-1)
    assert gain[RF_OLD, "mae_high"] == pytest.approx(-1)
