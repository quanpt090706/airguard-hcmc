"""AirGuard HCMC: dashboard dự báo PM2.5, NO₂ và O₃ tại 6 trạm ở TP.HCM.

Chạy từ thư mục gốc của repo: ``streamlit run app/streamlit_app.py``.
Giao diện dựa trên ``forecasting-app`` trong github.com/streamlit/demos.
"""

from pathlib import Path

import streamlit as st
from utils import data

st.set_page_config(page_title="AirGuard HCMC", page_icon=":material/air:", layout="wide")

missing = data.missing_files()
if missing:
    steps = [
        "airguard.data.prepare --download", "airguard.data.quality", "airguard.features.build",
        "airguard.models.baselines", "airguard.features.split",
        "airguard.models.linear_baseline", "airguard.models.linear_baseline --test",
        "airguard.models.train_trees", "airguard.models.train_regression", "airguard.evaluation.run",
    ]
    st.error("Chưa có đủ file kết quả. Chạy lần lượt các lệnh dưới đây tại thư mục gốc.", icon=":material/folder_off:")
    st.code("\n".join(f"python -m {step}" for step in steps), language="bash")
    with st.expander(f"{len(missing)} file còn thiếu"):
        st.markdown("\n".join(f"- `{name}`" for name in missing))
    st.stop()

STATIC = Path(__file__).parent / "static"
variant = "dark" if st.context.theme.type == "dark" else "light"
st.logo(STATIC / f"logo-{variant}.svg", icon_image=STATIC / "icon.svg", size="large")

PAGES = [
    ("forecast", "Dự báo", "insights"),
    ("replay", "Phát lại", "history"),
    ("compare", "So sánh model", "compare_arrows"),
    ("what_if", "Thử tay", "tune"),
]
st.navigation(
    [
        st.Page(
            f"app_pages/{name}.py",
            title=title,
            icon=f":material/{icon}:",
            default=name == "forecast",
        )
        for name, title, icon in PAGES
    ],
    position="top",
).run()
