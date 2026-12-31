"""Các mảnh giao diện dùng chung: đầu trang, đầu thẻ, bộ chọn và cách viết số."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING

import pandas as pd
from airguard.config import HORIZONS, INTERVAL_LEVEL, POLLUTANTS, STATIONS, UNIT

import streamlit as st
from utils import data

if TYPE_CHECKING:
    from streamlit.delta_generator import DeltaGenerator

DEFAULT_STATION = 4
DEFAULT_MOMENT = pd.Timestamp("2021-06-10 16:00")

# Tên màu trong theme ứng với từng chất, dùng cho st.metric và Markdown.
COLORS = {"pm25": "orange", "no2": "violet", "o3": "green"}


def number(value: float, digits: int = 0) -> str:
    """Viết số kiểu Việt Nam: 6.240 và 5,8."""
    # Làm tròn 0,5 lên như nhãn trên biểu đồ; mặc định Python làm tròn 42,5 thành 42.
    exact = Decimal(str(round(float(value), 6)))
    text = f"{exact.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP):,}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("-")
    return text.translate(str.maketrans(",.-", ".,−"))


def number_or_missing(value: float, digits: int = 0) -> str:
    """Như ``number``, nhưng ghi "chưa có" khi model chưa nộp kết quả."""
    return "chưa có" if pd.isna(value) else number(value, digits)


def number_1(value: float) -> str:
    """Số một chữ số thập phân, dùng cho bảng."""
    return number(value, 1)


def signed(value: float, digits: int = 0) -> str:
    text = number(value, digits)
    return text if text.startswith("−") or not text.strip("0,") else f"+{text}"


def change(value: float, digits: int = 0) -> str:
    """Ví dụ "tăng 3", "giảm 4" hoặc "không đổi"."""
    text = number(abs(value), digits)
    if not text.strip("0,"):
        return "không đổi"
    return f"{'tăng' if value > 0 else 'giảm'} {text}"


LEVEL = f"{INTERVAL_LEVEL:.0%}"  # "80%"
BAND = f"Khoảng dao động {LEVEL}"


def anomalies(history: pd.DataFrame) -> list[dict]:
    """Các số đo bị gắn cờ trong ``history``, mới nhất ở cuối.

    Phải có số đo giờ sau mới biết số đã về lại hay chưa, nên số đo ở giờ cuối
    (giờ hiện tại) chỉ là "cần kiểm tra", chưa kết luận là lỗi cảm biến.
    """
    now = history["time"].iloc[-1]
    return [
        {
            "time": row["time"],
            "name": POLLUTANTS[row["anomaly"]],
            "value": row[row["anomaly"]],
            "confirmed": row["time"] < now,
            "reason": row["anomaly_reason"],
        }
        for _, row in history[history["anomaly"] != ""].iterrows()
    ]


def anomaly_text(item: dict) -> tuple[str, str]:
    """(tiêu đề, giải thích) cho một số đo bị gắn cờ."""
    title = f"{item['time']:%H:%M %d/%m} · {item['name']} = {number(item['value'])}"
    if item["confirmed"]:
        return title, (
            f"{item['reason']}, nghi lỗi cảm biến. Đã loại khỏi dữ liệu học và không dùng khi chấm điểm."
        )
    return title, (
        "Cao bất thường so với giờ trước. Cần số đo giờ sau để biết là lỗi cảm biến hay ô nhiễm thật."
    )


def horizon_label(hours: int) -> str:
    return f"{hours} giờ"


def page_header(title: str, caption: str, icon: str) -> None:
    """Tiêu đề trang và dòng phụ."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title(title, icon=icon, anchor=False)
            st.caption(caption)


def card_header(
    title: str, caption: str | None = None, *, help: str | None = None
) -> DeltaGenerator:
    """Vẽ tiêu đề của thẻ, trả về khung bên phải để đặt nút điều khiển."""
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        with st.container(gap=None):
            st.markdown(f"**{title}**", help=help)
            if caption:
                st.caption(caption)
        controls = st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            width="content",
        )
    return controls


def points(lines: list[tuple[str, str]]) -> None:
    """Danh sách ý ngắn, mỗi ý là (icon, Markdown)."""
    with st.container(gap="medium"):
        for icon, text in lines:
            with st.container(horizontal=True, gap="small", wrap=False):
                st.markdown(f":primary[{icon}]", width="content")
                st.markdown(text)


# Các bộ chọn dưới đây dùng chung khóa giữa các trang. persist_state="session"
# giữ lựa chọn khi đổi trang.


def station_picker() -> int:
    return st.selectbox(
        "Trạm",
        list(STATIONS),
        index=list(STATIONS).index(DEFAULT_STATION),
        format_func=lambda station: STATIONS[station].label,
        key="station",
        persist_state="session",
    )


def moment_picker(station: int) -> pd.Timestamp:
    """Chọn ngày trong cùng miền để giữ được lựa chọn khi đổi trạm."""
    day = st.date_input(
        "Ngày",
        DEFAULT_MOMENT.date(),
        min_value=data.FIRST_ISSUE.date(),
        max_value=data.LAST_ISSUE.date(),
        format="DD/MM/YYYY",
        key="day",
        persist_state="session",
    )
    hour = st.slider(
        "Giờ hiện tại",
        0,
        23,
        DEFAULT_MOMENT.hour,
        format="%d:00",
        key="hour",
        persist_state="session",
    )
    return pd.Timestamp(day) + pd.Timedelta(hours=hour)


def forecast_notice(station: int, moment: pd.Timestamp) -> bool:
    """Báo giờ phát gần nhất khi giờ chọn không có dự báo."""
    if not data.forecast_at(station, moment).empty:
        return False
    nearest = data.nearest_issue_time(station, moment)
    st.info(f"Không có dự báo ở giờ này. Giờ gần nhất có dự báo: {nearest:%d/%m/%Y %H:%M}.", icon=":material/event_busy:")
    return True


def horizon_picker(label: str = "Dự báo trước") -> int:
    return st.segmented_control(
        label,
        HORIZONS,
        default=HORIZONS[0],
        format_func=horizon_label,
        required=True,
        key="horizon",
        persist_state="session",
    )


def pollutant_picker(container: DeltaGenerator) -> str:
    return container.segmented_control(
        "Chất",
        list(POLLUTANTS),
        default="pm25",
        format_func=POLLUTANTS.get,
        required=True,
        key="pollutant",
        persist_state="session",
        label_visibility="collapsed",
    )


def pollutant_metric(
    pollutant: str, value: float, chip: str, note: str, trend: pd.Series
) -> None:
    """Thẻ số của một chất kèm biểu đồ nhỏ 24 giờ qua."""
    st.metric(
        POLLUTANTS[pollutant],
        f"{number(value)} {UNIT}",
        chip,
        delta_color=COLORS[pollutant],
        delta_arrow="off",
        delta_description=note,
        chart_data=trend,
        chart_type="area",
        border=True,
        height=178,
    )
