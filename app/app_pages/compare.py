"""So sánh model: học chung ba chất có tốt hơn học riêng từng chất không."""

import pandas as pd
from airguard.config import (
    ALL_STATIONS,
    HORIZONS,
    MODELS,
    MULTI_TASK,
    POLLUTANTS,
    SINGLE_TASK,
    STATIONS,
    UNIT,
)
from utils import charts, data, ui

import streamlit as st

CHART_HEIGHT = 340
# nhãn: (cột, ghi chú, chữ số thập phân)
METRICS = {"MAE": ("mae", 1), "RMSE": ("rmse", 1), "R²": ("r2", 2)}

with st.sidebar:
    st.markdown("**Bộ lọc**")
    station = st.selectbox(
        "Trạm",
        [ALL_STATIONS, *STATIONS],
        format_func=lambda s: "Tất cả các trạm" if s == ALL_STATIONS else STATIONS[s].label,
        key="compare_station",
        persist_state="session",
    )
    metric = st.selectbox("Chỉ số", list(METRICS), index=1, key="compare_metric", persist_state="session")
    horizon = ui.horizon_picker("Mốc dự báo")
    st.caption("Mọi model được chấm trên cùng một tập Test.")

ui.page_header("So sánh model", "Học chung có tốt hơn học riêng không?", ":material/compare_arrows:")

column, digits = METRICS[metric]
is_r2 = metric == "R²"
everything = data.metrics()
scores = everything[everything["station"] == station]

# Học chung so với học riêng, theo từng mốc và từng chất.
wide = scores.pivot_table(index=["horizon", "pollutant"], columns="model", values=column)
single, multi = wide[SINGLE_TASK], wide[MULTI_TASK]
gain = (multi - single) if is_r2 else (single - multi) / single * 100
gain = gain.rename("gain").reset_index()

chart_col, table_col = st.columns(2)
with chart_col.container(border=True, height="stretch"):
    ui.card_header(
        "Học chung tăng R² bao nhiêu?" if is_r2 else "Học chung giảm sai số bao nhiêu?",
        "So với ba Random Forest riêng. Trên 0 là học chung tốt hơn.",
    )
    st.echarts_chart(
        charts.reduction_chart(gain, HORIZONS, as_r2=is_r2),
        height=CHART_HEIGHT,
        alt="Mức học chung tốt hơn học riêng ở từng mốc và từng chất",
    )

with table_col.container(border=True, height="stretch"):
    ui.card_header(
        f"{metric} ở mốc {horizon} giờ",
        "Càng cao càng tốt" if is_r2 else f"{UNIT}, càng thấp càng tốt",
    )
    at = wide.xs(horizon, level="horizon").reindex(columns=list(MODELS)).T
    at.index = [MODELS[m] for m in at.index]
    at.columns = [POLLUTANTS[p] for p in at.columns]
    shown = at[list(POLLUTANTS.values())].map(lambda v: ui.number_or_missing(v, digits))
    mark = f"background-color: {charts.theme('primaryColor')}24; font-weight: 700"
    styled = shown.style.apply(
        lambda row: [mark if row.name == MODELS[MULTI_TASK] else ""] * len(row), axis=1
    )
    st.dataframe(
        styled,
        height="content",
        column_config={
            name: st.column_config.TextColumn(alignment="right") for name in POLLUTANTS.values()
        },
    )

main = everything[(everything["model"] == MULTI_TASK) & (everything["horizon"] == horizon)]
chosen = main[main["station"] == station]
# Sai số của từng trạm chia cho sai số chung của chất đó, rồi lấy trung bình ba chất.
rmse = main.pivot_table(index="station", columns="pollutant", values="rmse")
relative = (rmse.drop(index=ALL_STATIONS) / rmse.loc[ALL_STATIONS]).mean(axis=1)
worst = relative.idxmax()

summary = chosen.set_index("pollutant").loc[list(POLLUTANTS)]
table = pd.DataFrame(
    {
        "MAE": summary["mae"].map(ui.number_1),
        "RMSE": summary["rmse"].map(ui.number_1),
        "R²": summary["r2"].map(lambda v: ui.number(v, 2)),
        f"Trong khoảng {ui.LEVEL}": summary["coverage"].map(lambda v: f"{ui.number(v * 100)}%"),
    }
)
table.index = [POLLUTANTS[p] for p in table.index]

main_col, side_col = st.columns([2, 1])
with main_col.container(border=True, height="stretch"):
    ui.card_header(
        f"{MODELS[MULTI_TASK]} ở mốc {horizon} giờ",
        f"MAE, RMSE tính bằng {UNIT}, càng thấp càng tốt. R² càng gần 1 càng tốt.",
        help=f"Cột cuối là tỉ lệ giá trị thật nằm trong khoảng dao động. Khoảng được đặt ở mức {ui.LEVEL}, "
        f"nên con số gần {ui.LEVEL} là khoảng đáng tin.",
    )
    st.dataframe(
        table,
        height="content",
        column_config={name: st.column_config.TextColumn(alignment="right") for name in table},
    )
with side_col:
    st.metric(
        "Trạm có sai số cao nhất",
        STATIONS[worst].label,
        border=True,
        help="Với từng chất, lấy RMSE của trạm chia cho RMSE của mọi trạm, rồi lấy trung bình "
        "ba chất. Tính cho Random Forest chung ở mốc đang chọn.",
    )
    st.metric("Số mẫu kiểm thử", ui.number(chosen["n"].max()), border=True)
