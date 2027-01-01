"""Vẽ hành trình của một dòng dữ liệu: mỗi chặng một hàm, trái là trước, phải là sau."""

from __future__ import annotations

import pandas as pd
from airguard.config import MODELS, POLLUTANTS, STATIONS, UNIT

import streamlit as st
from utils import charts, ui

STEP_NAMES = {1: "Dữ liệu vào", 2: "Làm sạch", 3: "Đặc trưng", 4: "Chuẩn hóa", 5: "Model đoán", 6: "Kết quả"}
# chặng: (làm gì, file code, chạy lúc nào)
STEP_NOTES = {
    1: ("Ghép số đo của trạm với thời tiết cùng giờ.", "src/airguard/data/prepare.py", "Chạy trước, lưu file"),
    2: ("Tìm số nhảy vọt do lỗi cảm biến và ô thiếu, rồi thay bằng giá trị giờ trước.",
        "src/airguard/data/clean.py", "Chạy trước, lưu file"),
    3: ("Tóm tắt 24 giờ thành một dòng 63 con số để model đọc được.",
        "src/airguard/features/build.py", "Gốc đọc từ file, giả định tính ngay"),
    4: ("Đưa các biến khác đơn vị về cùng thang đo: (số gốc − trung bình) ÷ độ lệch chuẩn, học từ Train.",
        "src/airguard/features/split.py", "Tính ngay"),
    5: ("Đưa cùng một dòng dữ liệu cho mọi model, mỗi model đoán ba chất.",
        "src/airguard/models/", "Tính ngay, model đã học từ trước"),
    6: ("Trộn số của Random Forest với số của baseline theo tỷ lệ đã chọn trước trên Validation.",
        "src/airguard/journey.py", "Tính ngay"),
}
WEATHER = {"temperature": "Nhiệt độ (°C)", "humidity": "Độ ẩm (%)", "wind_speed": "Gió (m/s)", "rain": "Mưa (mm)"}
VARIABLES = {**POLLUTANTS, **WEATHER}
MAIN_FEATURES = [
    "pm25", "pm25_lag_1h", "pm25_lag_3h", "pm25_mean_3h", "pm25_mean_24h",
    "wind_speed", "wind_speed_mean_3h", "hour",
]  # fmt: skip


def show_value(value: float) -> str:
    return "thiếu" if pd.isna(value) else ui.number(value, 1)


def feature_label(name: str) -> str:
    """Đổi tên cột sang tiếng Việt, ví dụ ``pm25_lag_3h`` thành "PM2.5, 3 giờ trước"."""
    if name == "hour":
        return "Giờ trong ngày"
    if name.startswith("station_"):
        return STATIONS[int(name.removeprefix("station_"))].label
    if "_lag_" in name:
        variable, hours = name.split("_lag_")
        return f"{VARIABLES[variable]}, {hours.removesuffix('h')} giờ trước"
    if "_mean_" in name:
        variable, hours = name.split("_mean_")
        return f"{VARIABLES[variable]}, trung bình {hours.removesuffix('h')} giờ"
    return f"{VARIABLES[name]}, hiện tại"


def before_after(base: float, value: float) -> str:
    """Chỉ ghi mũi tên khi giá trị thật sự đổi, để mắt tìm ra chỗ đổi ngay."""
    if abs(value - base) < 1e-9:
        return show_value(base)
    return f"{show_value(base)} → {show_value(value)}"


def hourly_table(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Bảng theo giờ với tên cột và cách viết số tiếng Việt."""
    table = rows[columns].map(show_value).rename(columns=VARIABLES)
    table.insert(0, "Giờ", rows["time"].dt.strftime("%d/%m %H:%M"))
    return table


def changed_cells(raw: pd.DataFrame, cleaned: pd.DataFrame) -> pd.DataFrame:
    """Các ô khác nhau giữa chặng 1 và chặng 2. Hai ô cùng thiếu là không đổi."""
    raw, cleaned = raw.set_index("time"), cleaned.set_index("time")
    cells = []
    for name in VARIABLES:
        different = raw[name].ne(cleaned[name]) & ~(raw[name].isna() & cleaned[name].isna())
        for time in raw.index[different]:
            cells.append({"time": time, "name": name, "before": raw.loc[time, name], "after": cleaned.loc[time, name]})
    return pd.DataFrame(cells, columns=["time", "name", "before", "after"])


def main_features(journey: dict) -> list[str]:
    """Vài đặc trưng tiêu biểu, thêm mọi đặc trưng đã đổi do thanh kéo."""
    base, changed = journey["base"].iloc[0], journey["changed"].iloc[0]
    moved = [name for name in base.index if base[name] != changed[name]]
    return list(dict.fromkeys([*MAIN_FEATURES, *moved]))


def show_input(journey: dict) -> None:
    raw = journey["raw"]
    before, after = st.columns([2, 3])
    with before:
        st.markdown("**Trước:** hai nguồn riêng, 4 giờ cuối")
        st.caption("Số đo của trạm (HealthyAir)")
        st.dataframe(hourly_table(raw.tail(4), list(POLLUTANTS)), hide_index=True)
        st.caption("Thời tiết (Open-Meteo)")
        st.dataframe(hourly_table(raw.tail(4), list(WEATHER)), hide_index=True)
    with after:
        st.markdown("**Sau:** một bảng 24 giờ, mỗi giờ một dòng")
        st.dataframe(hourly_table(raw.iloc[::-1], list(VARIABLES)), hide_index=True, height=380)


def show_cleaning(journey: dict) -> None:
    raw, cleaned = journey["raw"], journey["cleaned"]
    cells = changed_cells(raw, cleaned)
    faults = raw.loc[raw["anomaly"].isin(cells["name"]), "anomaly"]
    # Ưu tiên vẽ chất bị nghi lỗi; không có thì vẽ biến được điền, cuối cùng là PM2.5.
    name = next(iter([*faults, *cells["name"], "pm25"]))
    chart, detail = st.columns([3, 2])
    with chart:
        st.markdown(f"**{VARIABLES[name]} trong 24 giờ, trước và sau khi làm sạch**")
        st.echarts_chart(charts.cleaning_chart(raw, cleaned, name), height=300, alt="Số đo trước và sau khi làm sạch")
    with detail:
        st.markdown("**Các ô đã sửa**")
        if cells.empty:
            st.markdown("24 giờ này không có ô nào phải sửa.")
        for cell in cells.itertuples():
            reason = "nghi lỗi cảm biến" if pd.notna(cell.before) else "ô thiếu"
            st.markdown(f"{cell.time:%d/%m %H:%M} · {VARIABLES[cell.name]} ({reason})")
            st.markdown(f"### {show_value(cell.before)} → {show_value(cell.after)}")
        st.caption(
            "Chỉ sửa khi số tăng vọt rồi giờ sau về gần mức cũ. Đỉnh không về gần mức cũ có thể là ô nhiễm thật nên "
            "được giữ. Giờ cuối chưa kết luận được vì chưa có giờ sau."
        )


def show_features(journey: dict) -> None:
    base, changed = journey["base"].iloc[0], journey["changed"].iloc[0]
    before, after = st.columns([2, 3])
    with before:
        st.markdown("**Trước:** 24 giờ đã làm sạch")
        st.dataframe(hourly_table(journey["cleaned"].iloc[::-1], ["pm25", "wind_speed"]), hide_index=True, height=340)
    with after:
        st.markdown("**Sau:** một dòng 63 con số, dưới đây là vài số tiêu biểu")
        names = main_features(journey)
        rows = [{"Đặc trưng": feature_label(n), "Giá trị": before_after(base[n], changed[n])} for n in names]
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=340)
    with st.expander("Xem đủ 63 đặc trưng"):
        rows = [{"Đặc trưng": feature_label(n), "Giá trị": before_after(base[n], changed[n])} for n in base.index]
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def show_scaling(journey: dict) -> None:
    original, scaled = journey["changed"].iloc[0], journey["changed_scaled"].iloc[0]
    rows = [
        {
            "Đặc trưng": feature_label(name),
            "Trước: đơn vị gốc": show_value(original[name]),
            "Sau: đã chuẩn hóa": ui.number(scaled[name], 2),
            "Ý nghĩa": "cao hơn trung bình" if scaled[name] > 0 else "thấp hơn trung bình",
        }
        for name in main_features(journey)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Số 0 là đúng bằng trung bình của Train. **Linear Regression, Ridge, Lasso, SVR** dùng cột đã chuẩn hóa vì chúng nhạy với độ lớn "
        "của số. **Random Forest và cây quyết định** dùng cột gốc vì chỉ hỏi lớn hơn hay nhỏ hơn một ngưỡng."
    )


def show_models(journey: dict) -> None:
    guesses = journey["guesses"].set_index(["model", "pollutant"])
    rows = []
    for model in [name for name in MODELS if name in guesses.index]:
        row = {"Model": MODELS[model]}
        for pollutant, label in POLLUTANTS.items():
            guess = guesses.loc[(model, pollutant)]
            row[label] = before_after(guess["base"], guess["value"])
        rows.append(row)
    st.markdown(f"**Trước:** một dòng 63 con số. **Sau:** mỗi model một dự báo cho mỗi chất ({UNIT})")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "Bảng này để so sánh. Hệ thống không chọn model thắng cuộc ở đây, vì lúc dự báo chưa ai biết số thật. "
        "Cách trộn ở chặng 6 đã được chốt từ trước trên tập Validation."
    )


def show_result(journey: dict, is_changed: bool) -> None:
    guesses = journey["guesses"].set_index(["model", "pollutant"])
    for column, row in zip(st.columns(3), journey["final"].to_dict("records"), strict=True):
        pollutant, weight = row["pollutant"], row["forest_weight"]
        forest = guesses.loc[(row["forest"], pollutant), "value"]
        baseline = guesses.loc[(row["baseline"], pollutant), "value"]
        with column.container(border=True, height="stretch"):
            st.metric(
                POLLUTANTS[pollutant],
                f"{ui.number(row['value'], 1)} {UNIT}",
                ui.signed(row["value"] - row["base"], 1),
                delta_color="off",
                delta_arrow="off",
                delta_description="so với dự báo gốc",
            )
            st.markdown(
                f"{ui.number(weight * 100)}% × {MODELS[row['forest']]} ({ui.number(forest, 1)})  \n"
                f"\\+ {ui.number((1 - weight) * 100)}% × {MODELS[row['baseline']]} ({ui.number(baseline, 1)})  \n"
                f"= **{ui.number(row['value'], 1)}**"
            )
            st.caption(f"Khoảng {ui.LEVEL}: {ui.number(row['low'], 1)} – {ui.number(row['high'], 1)}")
            if is_changed:
                st.caption("Đang đổi điều kiện nên không so với số thật.")
            else:
                st.markdown(f"Số thật sau đó: **{ui.number(row['y_true'], 1)}**")
            if weight < 0.5:
                st.caption("Phần lớn là baseline, nên đổi thời tiết ít làm số này thay đổi.")


def show_step(step: int, journey: dict, is_changed: bool = False) -> None:
    """Vẽ phần giải thích chung rồi đến số liệu của chặng ``step``."""
    action, code, when = STEP_NOTES[step]
    with st.container(border=True):
        st.markdown(f"#### Chặng {step}. {STEP_NAMES[step]}")
        st.markdown(action)
        st.caption(f":material/code: `{code}`   ·   :material/schedule: {when}")
        if step == 6:
            show_result(journey, is_changed)
        else:
            {1: show_input, 2: show_cleaning, 3: show_features, 4: show_scaling, 5: show_models}[step](journey)
