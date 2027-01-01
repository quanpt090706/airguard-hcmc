"""Kiểm thử giao diện bằng AppTest và các bảng của utils.data."""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from airguard.config import HORIZONS, MODELS, POLLUTANTS
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from utils import charts, data, ui  # noqa: E402

PAGES = ["forecast", "replay", "what_if", "compare"]
ROOT = Path(__file__).resolve().parents[1]


def open_page(page: str = "forecast") -> AppTest:
    if data.missing_files():
        pytest.skip("Thiếu dữ liệu hoặc model đã tạo cho dashboard")
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    if page != "forecast":
        at = at.switch_page(f"app_pages/{page}.py").run()
    return at


def click(at: AppTest, label: str) -> AppTest:
    return next(b for b in at.button if b.label == label).click().run()


def metric_values(at: AppTest) -> list[str]:
    return [m.value for m in at.metric]


@pytest.mark.parametrize("page", PAGES)
def test_page_opens(page):
    assert not open_page(page).exception


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("station", range(1, 7))
def test_every_station_opens_on_every_page(page, station):
    at = open_page(page)
    key = "compare_station" if page == "compare" else "station"
    at.sidebar.selectbox(key=key).select(station).run()
    assert not at.exception


def test_station_and_horizon_change_forecast():
    at = open_page()
    first = metric_values(at)
    at.sidebar.selectbox(key="station").select(6).run()
    assert metric_values(at) != first
    second = metric_values(at)
    at.sidebar.segmented_control(key="horizon").set_value(24).run()
    assert metric_values(at) != second


def test_station_survives_page_switch():
    at = open_page()
    at.sidebar.selectbox(key="station").select(2).run()
    at = at.switch_page("app_pages/replay.py").run()
    assert at.sidebar.selectbox(key="station").value == 2
    assert not at.exception


def position(at: AppTest) -> pd.Timestamp:
    return pd.Timestamp(at.session_state["replay_time"])


def test_replay_moves_one_hour_and_clamps():
    at = open_page("replay")
    start = pd.Timestamp("2021-06-08")
    end = data.LAST_ISSUE
    assert position(at) == ui.DEFAULT_MOMENT
    before = position(at)
    at = click(at, "Tiến 1 giờ")
    assert position(at) - before == pd.Timedelta(hours=1)
    at = click(at, "Lùi 1 giờ")
    assert position(at) == before

    at.slider(key="replay_time").set_value(start.to_pydatetime()).run()
    assert position(click(at, "Lùi 1 giờ")) == start
    at.slider(key="replay_time").set_value(end.to_pydatetime()).run()
    assert position(click(at, "Tiến 1 giờ")) == end


def test_replay_play_ticks_once_and_stops_at_end():
    at = open_page("replay")
    before = position(at)
    at.session_state["replay_playing"] = True
    at.run()
    assert position(at) - before == pd.Timedelta(hours=1)
    at.sidebar.segmented_control(key="horizon").set_value(6).run()  # Rerun thường không tiến
    assert position(at) - before == pd.Timedelta(hours=1)

    end = data.LAST_ISSUE
    at.session_state["replay_time"] = (end - pd.Timedelta(hours=1)).to_pydatetime()
    at.session_state["replay_clock"] = float("-inf")
    at.run()
    assert position(at) == end
    assert at.session_state["replay_playing"] is False


def test_replay_chart_hides_future_measurements(monkeypatch):
    options = []
    original = charts.forecast_chart

    def capture(*args, **kwargs):
        options.append(original(*args, **kwargs))
        return options[-1]

    monkeypatch.setattr(charts, "forecast_chart", capture)
    at = open_page("replay")
    at.sidebar.selectbox(key="station").select(4).run()
    at.sidebar.segmented_control(key="horizon").set_value(6).run()
    target = "2021-06-30T16:00:00"
    for hour in (10, 16, 15):  # Dừng ở 10h, tiến tới 16h rồi lùi về 15h
        now = datetime(2021, 6, 30, hour)
        at.slider(key="replay_time").set_value(now).run()
        assert not at.exception
        points = {}
        for series in options[-1]["series"]:
            pairs = [p["value"] if isinstance(p, dict) else p for p in series["data"]]
            points.setdefault(series["name"], []).extend(pairs)
        for name, pairs in points.items():
            if name not in ("Dự báo", ui.BAND):
                assert all(datetime.fromisoformat(time) <= now for time, _ in pairs), name
        seen = [value for pairs in points.values() for _, value in pairs]
        if hour == 16:
            assert [target, 156.0] in points["Số đo"]
            assert [target, 19.9] in points["Dự báo trước đó"]
        else:
            assert 156.0 not in seen
        if hour == 10:
            assert [target, 19.9] in points["Dự báo"]


def test_replay_mae_uses_only_targets_reached_by_clock():
    at = open_page("replay")
    start = pd.Timestamp("2021-06-30")
    at.sidebar.date_input(key="replay_start").set_value(start.date()).run()
    at.sidebar.segmented_control(key="horizon").set_value(6).run()
    observations = data.observations(4).set_index("time")
    forecasts = data.forecasts(4)
    for hour in (10, 15, 16):
        moment = start + pd.Timedelta(hours=hour)
        at.slider(key="replay_time").set_value(moment.to_pydatetime()).run()
        table = at.dataframe[0].value
        eligible = forecasts.loc[
            forecasts.horizon.eq(6) & forecasts.issued_at.ge(start)
            & (forecasts.issued_at + pd.Timedelta(hours=6) <= moment)
        ]
        for pollutant, name in POLLUTANTS.items():
            rows = eligible.loc[eligible.pollutant.eq(pollutant)]
            target = rows.issued_at + pd.Timedelta(hours=6)
            actual = observations[pollutant].reindex(target).to_numpy()
            keep = (observations.anomaly.reindex(target).to_numpy() != pollutant) & ~np.isnan(actual)
            expected = np.abs(rows.value.to_numpy() - actual)[keep].mean()
            baseline = np.abs(rows.baseline.to_numpy() - actual)[keep].mean()
            assert table.loc[name, "Model"] == ui.number(expected, 1)
            assert table.loc[name, "Giữ số hiện tại"] == ui.number(baseline, 1)


def test_replay_start_day_resets_position_and_error_table():
    at = open_page("replay")
    start = pd.Timestamp("2021-06-03 00:00")
    at.sidebar.date_input(key="replay_start").set_value(start.date()).run()
    assert position(at) == start
    at.sidebar.segmented_control(key="horizon").set_value(6).run()
    assert not at.dataframe  # Chưa có dự báo nào biết kết quả

    # Lúc 08:00 chỉ dự báo phát lúc 01:00 và 02:00 được chấm. Dự báo lúc 00:00 không
    # có trong Test vì số đo PM2.5 ở giờ đích 06:00 bị nghi lỗi cảm biến.
    at.slider(key="replay_time").set_value(datetime(2021, 6, 3, 8)).run()
    obs = data.observations(4).set_index("time")
    assert obs["anomaly"][start + pd.Timedelta(hours=6)] == "pm25"
    assert data.forecast_at(4, start).empty
    table = at.dataframe[0].value
    issued = [start + pd.Timedelta(hours=1), start + pd.Timedelta(hours=2)]
    for pollutant, name in POLLUTANTS.items():
        rows = data.forecasts(4)
        rows = rows[(rows["horizon"] == 6) & (rows["pollutant"] == pollutant)]
        rows = rows[rows["issued_at"].isin(issued)]
        truth = obs[pollutant].reindex(rows["issued_at"] + pd.Timedelta(hours=6)).to_numpy()
        expected = np.abs(rows["value"].to_numpy() - truth).mean()
        assert len(rows) == len(issued)
        assert table.loc[name, "Model"] == ui.number(expected, 1)


def test_what_if_untouched_changes_move_and_reset():
    at = open_page("what_if")
    at.session_state["journey_step"] = 6
    at.run()

    def deltas() -> list[str]:
        return [m.delta for m in at.metric]

    base = deltas()
    assert all(d.strip("+−0,. ") == "" for d in base)  # Chưa đổi thì không đổi
    wind = at.sidebar.slider(key="wi_wind_speed")
    wind.set_value(min(wind.value + 3, 12.0)).run()
    assert deltas() != base
    click(at, "Đặt lại")
    assert deltas() == base


@pytest.mark.parametrize(("hour", "expected"), [(10, 20.6), (16, 156.0)])
def test_what_if_slider_matches_measurement(hour, expected):
    at = open_page("what_if")
    at.session_state["journey_step"] = 6
    at.run()
    at.sidebar.date_input(key="day").set_value(date(2021, 6, 30)).run()
    at.sidebar.slider(key="hour").set_value(hour).run()
    slider = at.sidebar.slider(key="wi_pm25")
    assert slider.value == expected
    assert all(m.delta.strip("+−0,. ") == "" for m in at.metric)  # Không có thay đổi giả
    slider.set_value(50.0).run()
    assert any(m.delta.strip("+−0,. ") for m in at.metric)
    click(at, "Đặt lại")
    assert at.sidebar.slider(key="wi_pm25").value == expected
    assert all(m.delta.strip("+−0,. ") == "" for m in at.metric)


def test_what_if_step_five_shows_linear_and_both_24_hour_baselines():
    at = open_page("what_if")
    at.sidebar.date_input(key="day").set_value(date(2021, 6, 30)).run()
    at.sidebar.slider(key="hour").set_value(10).run()
    at.sidebar.segmented_control(key="horizon").set_value(24).run()
    at.sidebar.slider(key="wi_pm25").set_value(50.0).run()
    at.session_state["journey_step"] = 5
    at.run()
    table = at.dataframe[0].value.set_index("Model")
    assert "Linear" in table.index
    for model in ("Giữ số hiện tại", "Số cùng giờ ngày gần nhất"):
        assert table.loc[model, "PM2.5"] == "20,6 → 50,0"


def test_what_if_warns_outside_train_range():
    at = open_page("what_if")
    assert data.train_ranges(4)["pm25"][1] == pytest.approx(79.74, abs=0.01)
    at.sidebar.selectbox(key="station").select(4).run()
    for value, warned in ((79.0, False), (100.0, True)):
        at.sidebar.slider(key="wi_pm25").set_value(value).run()
        assert any("PM2.5" in w.value and "Train" in w.value for w in at.warning) is warned


@pytest.mark.parametrize(("station", "day", "hour", "shown", "outside", "bound"), [
    (2, 25, 0, 4.6, 4.7, "4,58"),
    (6, 13, 10, 0.2, 0.1, "0,22"),
])
def test_what_if_checks_unrounded_wind_until_edited(station, day, hour, shown, outside, bound):
    at = open_page("what_if")
    at.session_state["station"] = station
    at.session_state["day"] = date(2021, 7, day)
    at.session_state["hour"] = hour
    at.run()
    wind = at.sidebar.slider(key="wi_wind_speed")
    assert wind.value == shown
    assert not any("Tốc độ gió" in w.value for w in at.warning)
    wind.set_value(outside).run()
    assert any("Tốc độ gió" in w.value and bound in w.value for w in at.warning)
    click(at, "Đặt lại")
    assert not at.exception
    assert not any("Tốc độ gió" in w.value for w in at.warning)


def test_what_if_sliders_cover_every_test_sample():
    at = open_page("what_if")
    samples = pd.read_parquet(ROOT / "data" / "processed" / "samples.parquet")
    test = samples[samples["split"] == "test"]
    for name in data.CONDITIONS:
        slider = at.sidebar.slider(key=f"wi_{name}")
        assert slider.min <= test[name].min() and test[name].max() <= slider.max


def test_what_if_save_scenario():
    at = open_page("what_if")
    at.session_state["journey_step"] = 6
    at.run()
    wind = at.sidebar.slider(key="wi_wind_speed")
    wind.set_value(min(wind.value + 3, 12.0)).run()
    click(at, "Lưu kịch bản")
    at.text_input(key="scenario_name").set_value("Gió mạnh")
    next(b for b in at.button if b.label == "Lưu").click().run()
    assert len(at.session_state["scenarios"]) == 1
    assert at.session_state["scenarios"][0]["name"] == "Gió mạnh"
    assert len(at.dataframe[0].value) == 1


def test_compare_models_and_r2():
    at = open_page("compare")
    assert len(at.dataframe[0].value) == len(MODELS)
    main = at.dataframe[1].value  # Model chính: đủ ba chỉ số cho từng chất
    assert list(main.index) == list(POLLUTANTS.values())
    assert list(main.columns[:3]) == ["MAE", "RMSE", "R²"]
    assert all(at.metric[i].value for i in range(2))
    at.sidebar.selectbox(key="compare_metric").select("R²").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == len(MODELS)


def test_data_tables():
    if data.missing_files():
        pytest.skip("Thiếu dữ liệu hoặc model đã tạo cho dashboard")
    for table, columns in [
        (data.observations(4), data.OBSERVATION_COLUMNS),
        (data.forecasts(4), data.FORECAST_COLUMNS),
        (data.metrics(), data.METRIC_COLUMNS),
        (data.what_if(4, ui.DEFAULT_MOMENT, 1, {}), data.WHAT_IF_COLUMNS),
    ]:
        assert list(table.columns) == columns
    forecast = data.forecasts(4)
    assert set(forecast["horizon"]) == set(HORIZONS)
    assert (forecast["low"] <= forecast["value"]).all()
    assert (forecast["value"] <= forecast["high"]).all()


def test_summary_follows_horizon() -> None:
    if data.missing_files():
        pytest.skip("Thiếu dữ liệu hoặc model đã tạo cho dashboard")
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "streamlit_app.py"), default_timeout=30).run()
    at.segmented_control(key="horizon").set_value(24).run()
    assert not at.exception
    assert any(m.value.startswith("Sau 24 giờ, PM2.5") for m in at.markdown)


def test_number_rounds_half_up() -> None:
    from utils import ui

    assert [ui.number(42.5), ui.number(6240), ui.number(5.75, 1)] == ["43", "6.240", "5,8"]
    assert ui.number(-0.04, 1) == "0,0"


def test_blend_beats_persistence_overall() -> None:
    """RF kết hợp có MAE thấp hơn persistence ở cả chín cặp gộp trạm."""
    if not (ROOT / "reports" / "metrics.csv").is_file():
        pytest.skip("Thiếu reports/metrics.csv")
    scores = data.metrics()
    all_stations = scores[scores.station.eq(0)].pivot_table(
        index=["horizon", "pollutant"], columns="model", values="mae"
    )
    assert (all_stations["rf_blend"] < all_stations["persistence"]).sum() == 9


def test_anomaly_needs_next_hour() -> None:
    """Đúng giờ tăng vọt chỉ là "cần kiểm tra"; có giờ sau mới kết luận nghi lỗi."""
    if not (ROOT / "data" / "processed" / "observations.parquet").is_file():
        pytest.skip("Thiếu observations.parquet")
    spike = pd.Timestamp("2021-06-03 06:00")
    at_spike = ui.anomalies(data.history(4, spike))
    after = ui.anomalies(data.history(4, spike + pd.Timedelta(hours=1)))
    assert at_spike[0]["value"] == pytest.approx(79.7, abs=0.05)
    assert [a["confirmed"] for a in at_spike] == [False]
    assert [a["confirmed"] for a in after] == [True]
    assert "Cần số đo giờ sau" in ui.anomaly_text(at_spike[0])[1]


def test_forecast_chart_draws_band_only_at_horizons() -> None:
    if not (ROOT / "reports" / "predictions.parquet").is_file():
        pytest.skip("Thiếu reports/predictions.parquet")
    from utils import charts

    now = ui.DEFAULT_MOMENT
    option = charts.forecast_chart(data.history(4, now), data.forecast_at(4, now), "pm25", selected=1)
    bands = [s for s in option["series"] if s["name"] == ui.BAND]
    assert len(bands) == len(HORIZONS)
    assert all(s["data"][0][0] == s["data"][1][0] for s in bands)  # Vạch đứng, không nối giữa các mốc
    line = next(s for s in option["series"] if s["name"] == "Dự báo")
    assert line["lineStyle"]["type"] == "dashed"


def test_what_if_warns_on_unusual_conditions() -> None:
    at = open_page("what_if")
    at.session_state["journey_step"] = 6
    at.run()
    assert not at.warning
    at.sidebar.slider(key="wi_rain").set_value(30.0).run()
    at.sidebar.slider(key="wi_humidity").set_value(30.0).run()
    texts = [w.value for w in at.warning]
    assert any("tổ hợp hiếm gặp" in t for t in texts)
    assert any("ngoài khoảng" in t for t in texts)


def test_journey_walks_six_steps():
    at = open_page("what_if")
    assert at.session_state["journey_step"] == 1
    for step in range(2, 7):
        at = click(at, "Bước tiếp")
        assert at.session_state["journey_step"] == step
        assert not at.exception
    assert next(button for button in at.button if button.label == "Bước tiếp").disabled
    assert not next(button for button in at.button if button.label == "Lùi").disabled


def test_slider_changes_steps_3_to_6_only():
    at = open_page("what_if")

    def screen(step: int) -> list[str]:
        at.session_state["journey_step"] = step
        at.run()
        assert not at.exception
        return [table.value.to_string() for table in at.dataframe] + [m.delta for m in at.metric]

    before = {step: screen(step) for step in range(1, 7)}
    wind = at.sidebar.slider(key="wi_wind_speed")
    wind.set_value(min(wind.value + 3, 12.0)).run()
    after = {step: screen(step) for step in range(1, 7)}
    assert [step for step in range(1, 7) if before[step] != after[step]] == [3, 4, 5, 6]


def test_fault_example_opens_step_2():
    at = open_page("what_if")
    at.session_state["journey_step"] = 2
    at = click(at.run(), "Xem ví dụ có lỗi cảm biến")
    station, moment = data.fault_example()
    assert not at.exception
    assert at.session_state["journey_step"] == 2
    assert (at.session_state["station"], at.session_state["day"], at.session_state["hour"]) == (
        station, moment.date(), moment.hour,
    )
    assert any("62,5 → 21,4" in m.value for m in at.markdown)


def test_hour_without_forecast_shows_notice():
    at = open_page()
    at.sidebar.date_input(key="day").set_value(date(2021, 6, 13)).run()
    at.sidebar.slider(key="hour").set_value(5).run()
    assert any("giờ gần nhất có dự báo" in item.value.lower() for item in at.info)


def test_missing_linear_shows_text(monkeypatch):
    scores = data.metrics()
    monkeypatch.setattr(data, "metrics", lambda: scores.loc[scores.model.ne("linear")])
    at = open_page("compare")
    table = at.dataframe[0].value
    text = table.loc[MODELS["linear"]].astype(str).str.cat(sep=" ")
    assert "chưa có" in text
    assert "NaN" not in table.astype(str).to_string()


def test_missing_files_show_command(monkeypatch):
    monkeypatch.setattr(data, "missing_files", lambda: ["models/ridge_1h.joblib"])
    at = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    commands = at.code[0].value.splitlines()
    split = commands.index("python -m airguard.features.split")
    fit = commands.index("python -m airguard.models.linear_baseline")
    predict = commands.index("python -m airguard.models.linear_baseline --test")
    assert split < fit < predict < commands.index("python -m airguard.evaluation.run")
    assert any("models/ridge_1h.joblib" in item.value for item in at.markdown)


def test_chart_breaks_line_at_missing_hour():
    from utils import charts

    assert charts.chart_value(float("nan")) is None
    assert charts.chart_value(12.34) == 12.3


def test_replay_hour_without_forecast_still_shows_observations():
    at = open_page("replay")
    at.slider(key="replay_time").set_value(datetime(2021, 6, 13, 5)).run()
    assert not at.exception
    assert position(at) == pd.Timestamp("2021-06-13 05:00")
