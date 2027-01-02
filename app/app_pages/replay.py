"""Phát lại: cho dữ liệu cũ chạy từng giờ và so dự báo với số thật."""

import time

import numpy as np
import pandas as pd
from airguard.config import POLLUTANTS, UNIT
from utils import charts, data, ui

import streamlit as st

CHART_HEIGHT = 380
DEFAULT_START = pd.Timestamp("2021-06-08").date()
DEFAULT_POSITION = ui.DEFAULT_MOMENT
HOUR = pd.Timedelta(hours=1)


def slide_ms(pos: pd.Timestamp, interval: float) -> int:
    """Thời gian trôi của biểu đồ: trọn một nhịp khi đi một giờ, 0 khi nhảy xa.

    Chỉ tính lại khi vị trí đổi, để bấm Tạm dừng giữa nhịp không làm biểu đồ giật.
    """
    state = st.session_state
    last, duration = state.get("replay_slide", (None, 0))
    if pos != last:
        near = last is not None and abs(pos - last) <= HOUR
        duration = round(1000 * interval) if near else 0
        state["replay_slide"] = (pos, duration)
    return duration


def go_to_start() -> None:
    """Đổi ngày bắt đầu thì đưa vị trí về 00:00 của ngày đó."""
    st.session_state["replay_time"] = pd.Timestamp(st.session_state["replay_start"]).to_pydatetime()


def errors(station: int, start: pd.Timestamp, now: pd.Timestamp, horizon: int) -> pd.DataFrame | None:
    """MAE của model và của "giữ số cũ" trên các dự báo đã biết kết quả."""
    rows = data.forecasts(station)
    rows = rows[(rows["horizon"] == horizon) & (rows["issued_at"] >= start)]
    rows = rows[rows["issued_at"] + pd.Timedelta(hours=horizon) <= now]
    obs = data.observations(station).set_index("time")
    out = {}
    for pollutant, name in POLLUTANTS.items():
        part = rows[rows["pollutant"] == pollutant]
        target = part["issued_at"] + pd.Timedelta(hours=horizon)
        truth = obs[pollutant].reindex(target).to_numpy()
        # Bỏ giờ đích bị nghi lỗi cảm biến.
        keep = (obs["anomaly"].reindex(target).to_numpy() != pollutant) & ~np.isnan(truth)
        if keep.any():
            out[name] = {
                "Model": np.abs(part["value"].to_numpy() - truth)[keep].mean(),
                "Giữ số hiện tại": np.abs(part["baseline"].to_numpy() - truth)[keep].mean(),
            }
    return pd.DataFrame(out).T if out else None


def replay_view(station: int, start: pd.Timestamp, end: pd.Timestamp, horizon: int, interval: float) -> None:
    """Phần chạy theo giờ. Chỉ tiến khi đang phát và đã đủ một nhịp."""
    state = st.session_state
    playing = state.get("replay_playing", False)
    if playing and time.monotonic() - state.get("replay_clock", float("-inf")) >= 0.8 * interval:
        state["replay_clock"] = time.monotonic()
        state["replay_time"] = min(pd.Timestamp(state["replay_time"]) + HOUR, end).to_pydatetime()
        if state["replay_time"] >= end:
            state["replay_playing"] = False
            st.rerun()
    pos = pd.Timestamp(state["replay_time"])

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            label, icon = ("Tạm dừng", ":material/pause:") if playing else ("Phát", ":material/play_arrow:")
            if st.button(label, icon=icon, type="primary", key="replay_toggle", disabled=pos >= end and not playing):
                state["replay_playing"] = not playing
                state["replay_clock"] = time.monotonic()
                st.rerun()
            if st.button("Lùi 1 giờ", icon=":material/skip_previous:"):
                state["replay_time"] = max(pos - HOUR, start).to_pydatetime()
            if st.button("Tiến 1 giờ", icon=":material/skip_next:"):
                state["replay_time"] = min(pos + HOUR, end).to_pydatetime()
            pos = pd.Timestamp(state["replay_time"])
            st.slider(
                "Thời điểm",
                start.to_pydatetime(),
                end.to_pydatetime(),
                step=HOUR.to_pytimedelta(),
                format="DD/MM HH:mm",
                key="replay_time",
                persist_state="session",
                label_visibility="collapsed",
                width="stretch",
            )
            pos = pd.Timestamp(state["replay_time"])
            st.markdown(f"**{pos:%d/%m · %H:%M}**", width="content")

    history = data.history(station, pos)
    forecast = data.forecast_at(station, pos)
    issued = data.forecasts(station)
    past = issued[issued["issued_at"] >= start]

    chart_col, side_col = st.columns([2, 1])
    with chart_col.container(border=True, height="stretch"):
        shown = POLLUTANTS[st.session_state.get("pollutant", "pm25")]
        pollutant = ui.pollutant_picker(
            ui.card_header(
                f"{shown}: dự báo và số thật",
                f"Số đo chỉ hiện đến giờ đang phát. Đường chấm là dự báo mốc {horizon} giờ đã phát trước đó. {UNIT}",
            )
        )
        st.echarts_chart(
            charts.forecast_chart(
                data.history(station, pos, hours=25),  # Dư một giờ để trôi ra khỏi mép trái
                forecast,
                pollutant,
                selected=horizon,
                past=past,
                slide_ms=slide_ms(pos, interval),
            ),
            height=CHART_HEIGHT,
            alt=f"{POLLUTANTS[pollutant]}: số đo đến hiện tại, dự báo tương lai và dự báo trước đó đã tới giờ đích",
        )

    with side_col:
        with st.container(border=True, height="stretch"):
            ui.card_header("Cảnh báo số đo", "24 giờ qua")
            odd = ui.anomalies(history)
            if not odd:
                st.markdown(":green[**Bình thường**], chưa thấy số đo nghi lỗi.")
            for item in odd:
                title, note = ui.anomaly_text(item)
                st.markdown(f":yellow[**{title}**]\n\n{note}")
            st.caption("Nồng độ cao kéo dài nhiều giờ là ô nhiễm thật, được giữ lại để học và chấm điểm.")
        with st.container(border=True, height="stretch"):
            ui.card_header("Sai số từ lúc bắt đầu", f"Mốc {horizon} giờ")
            table = errors(station, start, pos, horizon)
            if table is None:
                st.caption("Chưa có dự báo nào đã biết kết quả.")
            else:
                st.dataframe(
                    table.map(ui.number_1),
                    column_config={
                        name: st.column_config.TextColumn(alignment="right") for name in table
                    },
                )
                st.caption(
                    f"MAE, {UNIT}, càng thấp càng tốt. Chỉ tính trên các giờ đã chạy qua; "
                    "kết quả trên cả tập Test xem ở trang So sánh model."
                )


# Khung chọn nằm ngoài fragment để đổi trạm hay mốc thì cả trang chạy lại.
with st.sidebar:
    st.markdown("**Phát lại**")
    station = ui.station_picker()
    start_day = st.date_input(
        "Từ ngày",
        DEFAULT_START,
        min_value=data.FIRST_ISSUE.date(),
        max_value=data.LAST_ISSUE.date(),
        format="DD/MM/YYYY",
        key="replay_start",
        persist_state="session",
        on_change=go_to_start,
    )
    speed = st.select_slider(
        "Tốc độ",
        [1, 2, 4],
        format_func=lambda n: f"{n} giờ mỗi giây",
        key="replay_speed",
        persist_state="session",
    )
    horizon = ui.horizon_picker("Mốc dự báo")
    st.caption("Mỗi bước tiến một giờ. Dự báo chỉ dùng dữ liệu đến giờ đang hiện. Chỉ chọn được ngày trong tập Test.")

ui.page_header(
    "Phát lại",
    "Cho dữ liệu cũ chạy từng giờ và so dự báo với số thật",
    ":material/history:",
)

start = max(pd.Timestamp(start_day), data.FIRST_ISSUE)
end = data.LAST_ISSUE
current = pd.Timestamp(st.session_state.get("replay_time", DEFAULT_POSITION))
st.session_state["replay_time"] = min(max(current, start), end).to_pydatetime()

interval = 1 / speed
run_every = interval if st.session_state.get("replay_playing") else None
st.fragment(run_every=run_every)(replay_view)(station, start, end, horizon, interval)
