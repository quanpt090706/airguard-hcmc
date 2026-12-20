"""Dự báo: ba chất tại một trạm và một thời điểm, kèm khoảng dao động."""

from airguard.config import HORIZONS, POLLUTANTS, STATIONS, UNIT
from utils import charts, data, ui

import streamlit as st

CHART_HEIGHT = 380

with st.sidebar:
    st.markdown("**Chọn dữ liệu**")
    station = ui.station_picker()
    now = ui.moment_picker(station)
    horizon = ui.horizon_picker()
    st.caption("Dữ liệu lịch sử 2021–2022, không phải số đo hôm nay.")

ui.page_header(
    "Dự báo", f"{STATIONS[station].label} · {now:%d/%m/%Y, %H:%M}", ":material/insights:"
)

history = data.history(station, now)
forecast = data.forecast_at(station, now)
if forecast.empty:
    st.info("Không có dự báo ở thời điểm này. Hãy chọn giờ khác.", icon=":material/event_busy:")
    st.stop()
by_key = forecast.set_index(["pollutant", "horizon"])

with st.container(horizontal=True):
    for pollutant in POLLUTANTS:
        row = by_key.loc[(pollutant, horizon)]
        ui.pollutant_metric(
            pollutant,
            row["value"],
            f"{ui.number(row['low'])} – {ui.number(row['high'])}",
            f"{ui.change(row['value'] - row['baseline'])} so với hiện tại",
            history[pollutant],
        )

chart_col, brief_col = st.columns([2, 1])
with chart_col.container(border=True, height="stretch"):
    pollutant = ui.pollutant_picker(
        ui.card_header("24 giờ qua và dự báo", f"Điểm lớn là mốc {horizon} giờ, vùng mờ là khoảng dao động, {UNIT}")
    )
    st.echarts_chart(
        charts.forecast_chart(history, forecast, pollutant, selected=horizon),
        height=CHART_HEIGHT,
        alt=f"Số đo {POLLUTANTS[pollutant]} 24 giờ qua và dự báo sau 1, 6, 24 giờ",
    )

with brief_col.container(border=True, height="stretch"):
    name = POLLUTANTS[pollutant]
    ui.card_header("Tóm tắt", f"Đọc nhanh kết quả của {name}")
    chosen = by_key.loc[(pollutant, horizon)]
    others = ", ".join(
        f"sau {h} giờ khoảng **{ui.number(by_key.loc[(pollutant, h), 'value'])}**"
        for h in HORIZONS
        if h != horizon
    )
    odd = history[history["anomaly"] != ""]
    if odd.empty:
        status = (":material/check_circle:", "Số đo 24 giờ qua :green[**bình thường**], không có dấu hiệu lỗi cảm biến.")
    else:
        last = odd.iloc[-1]
        status = (
            ":material/warning:",
            f"Có số đo :yellow[**bất thường**] lúc {last['time']:%H:%M %d/%m}: "
            f"{POLLUTANTS[last['anomaly']]} = {ui.number(last[last['anomaly']])}.",
        )
    ui.points(
        [
            (
                ":material/schedule:",
                f"Sau {horizon} giờ, {name} khoảng **{ui.number(chosen['value'])}**, nhiều khả năng từ "
                f"**{ui.number(chosen['low'])} đến {ui.number(chosen['high'])}**.",
            ),
            (
                ":material/compare_arrows:",
                f"Các mốc khác: {others}. Dự báo càng xa, khoảng dao động càng rộng.",
            ),
            status,
            (":material/account_tree:", "Model: **Random Forest đa nhiệm**"),
        ]
    )
