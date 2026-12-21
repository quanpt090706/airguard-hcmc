"""Thử tay: đổi điều kiện giả định và xem dự báo của model thay đổi ra sao."""

import pandas as pd
from airguard.config import POLLUTANTS, STATIONS, UNIT
from utils import charts, data, ui

import streamlit as st

CHART_HEIGHT = 260
# khóa: (tên, đơn vị, thấp nhất, cao nhất, bước)
SLIDERS = {
    "pm25": ("PM2.5 hiện tại", UNIT, 0.0, 150.0, 1.0),
    "wind_speed": ("Tốc độ gió", "m/s", 0.0, 12.0, 0.1),
    "rain": ("Lượng mưa", "mm", 0.0, 50.0, 0.5),
    "temperature": ("Nhiệt độ", "°C", 18.0, 42.0, 0.1),
    "humidity": ("Độ ẩm", "%", 20.0, 100.0, 1.0),
}
assert set(SLIDERS) == set(data.CONDITIONS)


def actual_values(station: int, now: pd.Timestamp) -> dict[str, float]:
    """Giá trị thật lúc ``now``, làm tròn theo bước thanh trượt để không tạo thay đổi giả."""
    row = data.observations(station).set_index("time").loc[now]
    out = {}
    for key, (_, _, low, high, step) in SLIDERS.items():
        value = min(max(float(row[key]), low), high)
        out[key] = round(round(value / step) * step, 2)
    return out


def unusual(station: int, values: dict[str, float]) -> list[str]:
    """Cảnh báo khi điều kiện giả định khác xa dữ liệu model đã thấy."""
    obs = data.observations(station)
    out = []
    for key, value in values.items():
        seen = obs.loc[obs["anomaly"] != key, key]
        low, high = seen.min(), seen.max()
        if not low <= value <= high:
            name, unit = SLIDERS[key][:2]
            out.append(
                f"{name} {ui.number(value, 1)} {unit} nằm ngoài khoảng đã gặp ở trạm này "
                f"({ui.number(low, 1)} – {ui.number(high, 1)}). Dự báo kém tin cậy."
            )
    if values["rain"] >= 2 and values["humidity"] < 60:
        out.append("Có mưa mà độ ẩm dưới 60% là tổ hợp hiếm gặp. Dự báo kém tin cậy.")
    return out


def reset() -> None:
    for key, value in st.session_state["wi_base"].items():
        st.session_state[f"wi_{key}"] = value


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
    times = data.issue_times(station)
    moment = ui.moment_picker(station)
    horizon = ui.horizon_picker()
now = min(max(moment, times[0]), times[-1])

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
    st.caption("Mỗi thanh bắt đầu ở số đo thật lúc đó.")

ui.page_header(
    "Thử tay",
    f"Kéo thanh trượt để xem dự báo thay đổi thế nào · {STATIONS[station].label}, {now:%d/%m/%Y %H:%M}",
    ":material/tune:",
)

history = data.history(station, now)
# Chỉ gửi điều kiện đã đổi, phần còn lại model dùng số thật.
changed = {k: st.session_state[f"wi_{k}"] for k in base if abs(st.session_state[f"wi_{k}"] - base[k]) > 1e-9}
result = data.what_if(station, now, horizon, changed).set_index("pollutant").loc[list(POLLUTANTS)]
result = result.reset_index()

if history["anomaly"].iloc[-1] == "pm25":
    st.warning("Số đo PM2.5 giờ này cao bất thường, cần kiểm tra.", icon=":material/warning:")
for text in unusual(station, {k: st.session_state[f"wi_{k}"] for k in base}):
    st.warning(text, icon=":material/report:")

with st.container(horizontal=True):
    for _, row in result.iterrows():
        ui.pollutant_metric(
            row["pollutant"],
            row["value"],
            ui.signed(row["value"] - row["base"], 1),
            "so với dự báo gốc",
            history[row["pollutant"]],
        )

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
