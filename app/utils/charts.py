"""Cấu hình ECharts cho AirGuard. Màu lấy từ theme trong .streamlit/config.toml."""

from __future__ import annotations

from typing import Any

import pandas as pd
from airguard.config import POLLUTANTS

import streamlit as st

LEGEND = {"top": 0, "right": 6, "icon": "roundRect", "itemGap": 16}


def theme(option: str) -> Any:
    """Một màu của theme sáng hoặc tối đang dùng, ví dụ ``"grayColor"``."""
    mode = "dark" if st.context.theme.type == "dark" else "light"
    return st.get_option(f"theme.{mode}.{option}")


def pollutant_color(pollutant: str) -> str:
    return theme("chartCategoricalColors")[list(POLLUTANTS).index(pollutant)]


def forecast_chart(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    pollutant: str,
    *,
    selected: int,
    truth: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Số đo 24 giờ qua, dự báo ở từng mốc và khoảng dao động của một chất.

    Điểm của mốc ``selected`` được vẽ nổi, hai mốc còn lại mờ đi.

    ``forecast`` là kết quả của ``data.forecast_at``. ``truth`` (cột ``time`` và
    tên chất) là số thật sau thời điểm dự báo, chỉ dùng khi phát lại. Số đo bị
    nghi lỗi trong ``history`` được khoanh lại.
    """
    color = pollutant_color(pollutant)
    now = history["time"].iloc[-1]
    current = float(history[pollutant].iloc[-1])
    rows = forecast[forecast["pollutant"] == pollutant].sort_values("horizon")
    times = [now, *(now + pd.to_timedelta(rows["horizon"], unit="h"))]

    def pairs(xs: Any, ys: Any) -> list[list[Any]]:
        return [[x.isoformat(), round(float(y), 1)] for x, y in zip(xs, ys, strict=True)]

    def point(horizon: int, pair: list[Any]) -> dict[str, Any]:
        if horizon == selected:
            return {
                "value": pair,
                "symbolSize": 16,
                "itemStyle": {"borderColor": theme("textColor"), "borderWidth": 2},
                "label": {"fontSize": 16, "fontWeight": 700},
            }
        return {"value": pair, "symbolSize": 7, "label": {"color": theme("grayColor")}}

    low, high = [current, *rows["low"]], [current, *rows["high"]]
    hidden = {
        "type": "line",
        "name": "Khoảng dao động",
        "stack": "band",
        "silent": True,
        "showSymbol": False,
        "lineStyle": {"width": 0},
        "tooltip": {"show": False},
        "itemStyle": {"color": color, "opacity": 0.35},
    }
    series: list[dict[str, Any]] = [
        {
            "type": "line",
            "name": "Số đo",
            "data": pairs(history["time"], history[pollutant]),
            "showSymbol": False,
            "itemStyle": {"color": theme("textColor")},
            "lineStyle": {"color": theme("textColor"), "width": 2, "opacity": 0.85},
            "markLine": {
                "silent": True,
                "symbol": "none",
                "lineStyle": {"type": "dashed", "color": theme("grayColor")},
                "label": {
                    "formatter": "Hiện tại",
                    "position": "end",
                    "color": theme("grayColor"),
                },
                "data": [{"xAxis": now.isoformat()}],
            },
        },
        {**hidden, "data": pairs(times, low)},
        {
            **hidden,
            "data": pairs(times, [h - l for h, l in zip(high, low, strict=True)]),
            "areaStyle": {"color": color, "opacity": 0.18},
        },
        {
            "type": "line",
            "name": "Dự báo",
            # Điểm đầu nối với số đo hiện tại nên không có nhãn hay chấm.
            "data": [
                {"value": [now.isoformat(), current], "symbolSize": 0, "label": {"show": False}},
                *map(point, rows["horizon"], pairs(times[1:], rows["value"])),
            ],
            "symbol": "circle",
            "symbolSize": 9,
            "itemStyle": {"color": color},
            "lineStyle": {"color": color, "width": 2.5},
            "label": {
                "show": True,
                "formatter": "%.0f",
                "position": "top",
                "color": theme("textColor"),
                "fontWeight": 600,
            },
            "z": 4,
        },
    ]
    if truth is not None and len(truth):
        series.append(
            {
                "type": "line",
                "name": "Số thật, hiện sau",
                "data": pairs([now, *truth["time"]], [current, *truth[pollutant]]),
                "showSymbol": False,
                "itemStyle": {"color": theme("grayColor")},
                "lineStyle": {"color": theme("grayColor"), "width": 2, "type": "dotted"},
            }
        )
    odd = history[history["anomaly"] == pollutant]
    if len(odd):
        series.append(
            {
                "type": "scatter",
                "name": "Bất thường",
                "data": pairs(odd["time"], odd[pollutant]),
                "symbolSize": 16,
                "itemStyle": {
                    "color": "transparent",
                    "borderColor": theme("yellowColor"),
                    "borderWidth": 2.5,
                },
                "label": {
                    "show": True,
                    "formatter": "Bất thường",
                    "position": "top",
                    "color": theme("yellowColor"),
                    "fontWeight": 600,
                },
                "z": 5,
            }
        )
    return {
        "legend": {**LEGEND, "data": [s["name"] for s in series if s["type"] == "line" and s is not series[1]]},
        "grid": {"left": 8, "right": 20, "top": 52, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f µg/m³"},
        "xAxis": {
            "type": "time",
            "splitLine": {"show": False},
            "axisLabel": {
                "formatter": {"day": "{dd}/{MM}", "hour": "{HH}:{mm}"},
                "hideOverlap": True,
            },
        },
        "yAxis": {"type": "value", "min": 0},
        "series": series,
    }


def what_if_chart(result: pd.DataFrame) -> dict[str, Any]:
    """Thanh ngang: dự báo gốc (xám) và giả định (màu của chất) cho từng chất.

    ``result`` là kết quả của ``data.what_if``.
    """
    names = [POLLUTANTS[p] for p in result["pollutant"]]
    label = {
        "show": True,
        "position": "right",
        "formatter": "%.0f",
        "color": theme("textColor"),
    }
    return {
        "grid": {"left": 8, "right": 36, "top": 8, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.1f µg/m³"},
        "xAxis": {"type": "value", "min": 0, "splitLine": {"show": False}},
        "yAxis": {"type": "category", "data": names, "inverse": True},
        "series": [
            {
                "type": "bar",
                "name": "Gốc",
                "data": [round(float(v), 1) for v in result["base"]],
                "itemStyle": {"color": theme("grayColor"), "opacity": 0.55},
                "label": label,
            },
            {
                "type": "bar",
                "name": "Giả định",
                "data": [
                    {"value": round(float(v), 1), "itemStyle": {"color": pollutant_color(p)}}
                    for p, v in zip(result["pollutant"], result["value"], strict=True)
                ],
                "label": label,
            },
        ],
    }


def reduction_chart(frame: pd.DataFrame, horizons: tuple[int, ...], *, as_r2: bool) -> dict[str, Any]:
    """Cột nhóm: mỗi mốc có ba cột, mỗi chất một cột.

    ``frame`` có cột ``horizon``, ``pollutant``, ``gain`` (% giảm sai số, hoặc
    mức tăng R² nếu ``as_r2``).
    """
    digits = 3 if as_r2 else 1
    series = []
    for pollutant, name in POLLUTANTS.items():
        rows = frame[frame["pollutant"] == pollutant].set_index("horizon")["gain"]
        series.append(
            {
                "type": "bar",
                "name": name,
                # Cột âm thì đặt nhãn bên dưới để không đè lên cột.
                "data": [
                    {
                        "value": round(float(rows[h]), digits),
                        "label": {"position": "top" if rows[h] >= 0 else "bottom"},
                    }
                    for h in horizons
                ],
                "itemStyle": {"color": pollutant_color(pollutant)},
                "label": {
                    "show": True,
                    "formatter": "%.3f" if as_r2 else "%.1f%%",
                    "color": theme("textColor"),
                },
            }
        )
    return {
        "legend": {**LEGEND, "data": list(POLLUTANTS.values())},
        "grid": {"left": 8, "right": 12, "top": 52, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "xAxis": {"type": "category", "data": [f"{h} giờ" for h in horizons]},
        "yAxis": {"type": "value", "boundaryGap": ["15%", "5%"], "axisLabel": {"formatter": "{value}" if as_r2 else "{value}%"}},
        "series": series,
    }
