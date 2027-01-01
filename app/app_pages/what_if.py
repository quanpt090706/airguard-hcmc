"""Thử tay: theo một dòng dữ liệu qua sáu chặng, và đổi điều kiện để xem dự báo phản ứng."""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from airguard.config import POLLUTANTS, STATIONS, UNIT
from utils import charts, data, journey_view, ui

import streamlit as st

CHART_HEIGHT = 260
# khóa: (tên, đơn vị, thấp nhất, cao nhất, bước)
SLIDERS = {
    "pm25": ("PM2.5 hiện tại", UNIT, 0.0, 200.0, 0.1),
    "wind_speed": ("Tốc độ gió", "m/s", 0.0, 12.0, 0.1),
    "rain": ("Lượng mưa", "mm", 0.0, 50.0, 0.1),
    "temperature": ("Nhiệt độ", "°C", 18.0, 42.0, 0.1),
    "humidity": ("Độ ẩm", "%", 20.0, 100.0, 1.0),
}
assert set(SLIDERS) == set(data.CONDITIONS)


def actual_values(station: int, now: pd.Timestamp) -> dict[str, float]:
    """Giá trị thật lúc ``now``, làm tròn một chữ số như số hiển thị."""
    row = data.observations(station).set_index("time").loc[now]
    out = {}
    for key, (_, _, low, high, _) in SLIDERS.items():
        value = min(max(float(row[key]), low), high)
        out[key] = float(Decimal(str(round(value, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return out


def unusual(station: int, values: dict[str, float]) -> list[str]:
    """Cảnh báo khi giá trị nằm ngoài khoảng Train của trạm này."""
    ranges = data.train_ranges(station)
    out = []
    for key, value in values.items():
        low, high = ranges[key]
        if not low <= value <= high:
            name, unit = SLIDERS[key][:2]
            out.append(
                f"{name} {ui.number(value, 1)} {unit} nằm ngoài khoảng trong dữ liệu Train của trạm này "
                f"({ui.number(low, 1)} – {ui.number(high, 1)}). Dự báo kém tin cậy."
            )
    if values["rain"] >= 2 and values["humidity"] < 60:
        out.append("Có mưa mà độ ẩm dưới 60% là tổ hợp hiếm gặp. Dự báo kém tin cậy.")
    return out


def reset() -> None:
    for key, value in st.session_state["wi_base"].items():
        st.session_state[f"wi_{key}"] = value


def go_to(step: int) -> None:
    st.session_state["journey_step"] = step


def open_fault_example() -> None:
    """Chuyển tới một giờ có số đo nghi lỗi. Chạy trong callback vì phải đổi các bộ chọn."""
    station, moment = data.fault_example()
    st.session_state["station"] = station
    st.session_state["day"] = moment.date()
    st.session_state["hour"] = moment.hour
    go_to(2)


@st.dialog("Lưu kịch bản", icon=":material/bookmark_add:")
def save_dialog(entry: dict) -> None:
    st.caption(entry["changed"] or "Chưa đổi điều kiện nào.")
    with st.form("save_scenario_form", border=False):
        name = st.text_input("Tên kịch bản", max_chars=40, key="scenario_name")
        submitted = st.form_submit_button("Lưu", type="primary", icon=":material/check:")
    if submitted and name.strip():
        st.session_state["scenarios"].append({**entry, "name": name.strip()})
        st.toast(f"Đã lưu **{name.strip()}**", icon=":material/bookmark_added:")
        st.rerun()


def delete_scenario() -> None:
    click = st.session_state["scenario_delete"]
    del st.session_state["scenarios"][click.row]


# Trạm và giờ dùng chung khóa với trang Dự báo, đổi ở đây thì bên kia đổi theo.
with st.sidebar:
    st.markdown("**Chọn dữ liệu**")
    station = ui.station_picker()
    now = ui.moment_picker(station)
    horizon = ui.horizon_picker()
if ui.forecast_notice(station, now):
    st.stop()

base = actual_values(station, now)
context = (station, now)
if st.session_state.get("wi_context") != context or any(f"wi_{k}" not in st.session_state for k in base):
    st.session_state["wi_context"] = context
    st.session_state["wi_base"] = base
    reset()
st.session_state.setdefault("scenarios", [])

with st.sidebar:
    st.divider()
    st.markdown("**Điều kiện giả định**")
    for key, (name, unit, low, high, step) in SLIDERS.items():
        st.slider(
            f"{name} ({unit})",
            low,
            high,
            step=step,
            format="%.0f" if step == 1 else "%.1f",
            key=f"wi_{key}",
            persist_state="session",
        )
    st.button("Đặt lại", icon=":material/restart_alt:", on_click=reset)
    st.caption("Mỗi thanh bắt đầu ở số đo thật lúc đó. Kéo thanh làm đổi chặng 3 đến 6; chặng 1 và 2 là số đo thật nên giữ nguyên.")

ui.page_header(
    "Thử tay",
    f"Theo một dòng dữ liệu từ số đo đến dự báo · {STATIONS[station].label}, {now:%d/%m/%Y %H:%M}, mốc {horizon} giờ",
    ":material/tune:",
)

history = data.history(station, now)
# Chỉ gửi điều kiện đã đổi, phần còn lại model dùng số thật.
changed = {k: st.session_state[f"wi_{k}"] for k in base if abs(st.session_state[f"wi_{k}"] - base[k]) > 1e-9}
journey = data.journey(station, now, horizon, changed)
result = journey["final"]

step = st.session_state.get("journey_step", 1)
with st.container(horizontal=True, vertical_alignment="center"):
    st.button("Lùi", icon=":material/arrow_back:", disabled=step == 1, on_click=go_to, args=(step - 1,))
    st.segmented_control(
        "Chặng",
        list(journey_view.STEP_NAMES),
        default=1,
        format_func=lambda n: f"{n}. {journey_view.STEP_NAMES[n]}",
        required=True,
        key="journey_step",
        persist_state="session",
        label_visibility="collapsed",
    )
    st.button(
        "Bước tiếp", icon=":material/arrow_forward:", type="primary", disabled=step == 6, on_click=go_to, args=(step + 1,)
    )
    if step == 2 and data.fault_example():
        st.button("Xem ví dụ có lỗi cảm biến", icon=":material/sensors_off:", on_click=open_fault_example)

if history["anomaly"].iloc[-1] == "pm25":
    st.warning("Số đo PM2.5 giờ này cao bất thường, cần kiểm tra.", icon=":material/warning:")
for text in unusual(station, {k: st.session_state[f"wi_{k}"] for k in base}):
    st.warning(text, icon=":material/report:")

journey_view.show_step(step, journey, is_changed=bool(changed))
if step < 6:
    st.stop()

chart_col, note_col = st.columns([5, 3])
with chart_col.container(border=True, height="stretch"):
    ui.card_header("Dự báo gốc và dự báo giả định", f"Mốc {horizon} giờ, {UNIT}. Xám là dự báo gốc.")
    st.echarts_chart(
        charts.what_if_chart(result),
        height=CHART_HEIGHT,
        alt="Dự báo gốc và dự báo giả định của ba chất",
    )

lines = [
    f"{SLIDERS[k][0]}: {ui.number(base[k], 1)} → **{ui.number(v, 1)} {SLIDERS[k][1]}**"
    for k, v in changed.items()
]
with note_col.container(border=True, height="stretch"):
    ui.card_header("Điều đã thay đổi")
    for line in lines:
        st.markdown(line)
    st.caption("Các điều kiện khác giữ nguyên." if lines else "Chưa thay đổi điều kiện nào.")
    st.markdown(":yellow[**Lưu ý**]")
    st.caption(
        "Đây là phản ứng của model, không chứng minh điều kiện này gây ra ô nhiễm. "
        "Giá trị khác xa dữ liệu đã học sẽ kém tin cậy."
    )
    if st.button("Lưu kịch bản", type="primary", icon=":material/bookmark_add:"):
        save_dialog(
            {
                "where": f"{STATIONS[station].label} · {now:%d/%m %H:%M}",
                "horizon": horizon,
                "changed": "; ".join(lines).replace("**", ""),
                **{POLLUTANTS[r["pollutant"]]: round(float(r["value"]), 1) for _, r in result.iterrows()},
            }
        )

if st.session_state["scenarios"]:
    table = pd.DataFrame(st.session_state["scenarios"])
    table = table[["name", "where", "horizon", "changed", *POLLUTANTS.values()]]
    table.insert(0, "actions", [[":material/delete: Xóa"]] * len(table))
    table["horizon"] = table["horizon"].map(ui.horizon_label)
    table["changed"] = table["changed"].replace("", "Không đổi")
    with st.container(border=True):
        ui.card_header("Kịch bản đã lưu", f"Giá trị dự báo, {UNIT}")
        st.dataframe(
            table,
            column_config={
                "actions": st.column_config.ButtonColumn(
                    "", type="tertiary", key="scenario_delete", on_click=delete_scenario, pinned=True
                ),
                "name": st.column_config.TextColumn("Tên", pinned=True),
                "where": st.column_config.TextColumn("Trạm và thời điểm"),
                "horizon": st.column_config.TextColumn("Mốc"),
                "changed": st.column_config.TextColumn("Điều đã đổi", width="large"),
                **{n: st.column_config.NumberColumn(n, format="localized") for n in POLLUTANTS.values()},
            },
            hide_index=True,
            alt="Các kịch bản đã lưu và dự báo của từng kịch bản",
        )
