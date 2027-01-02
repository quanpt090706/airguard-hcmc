"""Thử tay: bài trình bày sáu chặng, chạy như video trên một ngày đo mô phỏng."""

from utils import data

import streamlit as st

# Trang này không có bộ chọn nào nên ẩn sidebar, và cho bài trình bày chiếm trọn phần dưới thanh tab.
st.html(
    """<style>
    [data-testid="stSidebar"], [data-testid="stExpandSidebarButton"] {display: none;}
    [data-testid="stMainBlockContainer"] {padding: 3.75rem 0 0; max-width: none;}
    [data-testid="stIFrame"] {display: block; height: max(620px, calc(100dvh - 3.75rem));}
    </style>"""
)
st.iframe(
    data.journey_page(),
    height=720,
    alt="Bài trình bày sáu chặng từ số đo đến dự báo",
)
