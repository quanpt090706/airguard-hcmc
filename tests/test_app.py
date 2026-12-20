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
from utils import data, ui  # noqa: E402

PAGES = ["forecast", "replay", "what_if", "compare"]


def open_page(page: str = "forecast") -> AppTest:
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


def test_station_and_horizon_change_forecast():
    at = open_page()
    first = metric_values(at)
    at.sidebar.selectbox(key="station").select(1).run()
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
    start = pd.Timestamp("2022-05-10")
    end = data.issue_times(4)[-1]
    assert position(at) == pd.Timestamp("2022-05-12 16:00")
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

    end = data.issue_times(4)[-1]
    at.session_state["replay_time"] = (end - pd.Timedelta(hours=1)).to_pydatetime()
    at.session_state["replay_clock"] = float("-inf")
    at.run()
    assert position(at) == end
    assert at.session_state["replay_playing"] is False


def test_replay_start_day_resets_position_and_error_table():
    at = open_page("replay")
    at.sidebar.date_input(key="replay_start").set_value(date(2022, 5, 12)).run()
    assert position(at) == pd.Timestamp("2022-05-12 00:00")
    at.sidebar.segmented_control(key="horizon").set_value(1).run()
    assert not at.dataframe  # Chưa có dự báo nào biết kết quả

    # Lúc 02:00 chỉ dự báo phát lúc 00:00 (đích 01:00) chấm được cho PM2.5,
    # vì giờ đích 02:00 của dự báo lúc 01:00 là số đo lỗi.
    at.slider(key="replay_time").set_value(datetime(2022, 5, 12, 2)).run()
    forecast = data.forecasts(4)
    obs = data.observations(4).set_index("time")
    table = at.dataframe[0].value
    for pollutant, name in POLLUTANTS.items():
        rows = forecast[(forecast["horizon"] == 1) & (forecast["pollutant"] == pollutant)]
        rows = rows.set_index("issued_at").loc[[pd.Timestamp("2022-05-12 00:00"), pd.Timestamp("2022-05-12 01:00")]]
        truth = obs[pollutant].reindex(rows.index + pd.Timedelta(hours=1)).to_numpy()
        if pollutant == "pm25":
            rows, truth = rows.iloc[:1], truth[:1]
        expected = np.abs(rows["value"].to_numpy() - truth).mean()
        assert table.loc[name, "Model"] == ui.number(expected, 1)


def test_what_if_untouched_changes_move_and_reset():
    at = open_page("what_if")
    base = metric_values(at)
    assert all(m.delta.strip("+−0,. ") == "" for m in at.metric)  # Chưa đổi thì không đổi
    wind = at.sidebar.slider(key="wi_wind_speed")
    wind.set_value(min(wind.value + 3, 12.0)).run()
    assert metric_values(at) != base
    click(at, "Đặt lại")
    assert metric_values(at) == base


def test_what_if_save_scenario():
    at = open_page("what_if")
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
    assert at.metric[2].value
    at.sidebar.selectbox(key="compare_metric").select("R²").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == len(MODELS)


def test_data_tables():
    for table, columns in [
        (data.observations(4), data.OBSERVATION_COLUMNS),
        (data.forecasts(4), data.FORECAST_COLUMNS),
        (data.metrics(), data.METRIC_COLUMNS),
        (data.what_if(4, pd.Timestamp("2022-05-12 16:00"), 1, {}), data.WHAT_IF_COLUMNS),
    ]:
        assert list(table.columns) == columns
    forecast = data.forecasts(4)
    assert set(forecast["horizon"]) == set(HORIZONS)
    assert (forecast["low"] <= forecast["value"]).all()
    assert (forecast["value"] <= forecast["high"]).all()


def test_summary_follows_horizon() -> None:
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "streamlit_app.py"), default_timeout=30).run()
    at.segmented_control(key="horizon").set_value(24).run()
    assert not at.exception
    assert any(m.value.startswith("Sau 24 giờ, PM2.5") for m in at.markdown)


def test_number_rounds_half_up() -> None:
    from utils import ui

    assert [ui.number(42.5), ui.number(6240), ui.number(5.75, 1)] == ["43", "6.240", "5,8"]
    assert ui.number(-0.04, 1) == "0,0"
