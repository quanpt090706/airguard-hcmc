"""Cấu hình ECharts cho AirGuard. Màu lấy từ theme trong .streamlit/config.toml."""

from __future__ import annotations

from typing import Any

import pandas as pd
from airguard.config import POLLUTANTS

import streamlit as st
from utils import ui

LEGEND = {"top": 0, "right": 6, "icon": "roundRect", "itemGap": 16}


def theme(option: str) -> Any:
    """Một màu của theme sáng hoặc tối đang dùng, ví dụ ``"grayColor"``."""
    mode = "dark" if st.context.theme.type == "dark" else "light"
    return st.get_option(f"theme.{mode}.{option}")


def pollutant_color(pollutant: str) -> str:
    return theme("chartCategoricalColors")[list(POLLUTANTS).index(pollutant)]


def chart_value(value: float) -> float | None:
    """Giờ thiếu số đo thành None để đường bị ngắt, vì JSON không có NaN."""
    return None if pd.isna(value) else round(float(value), 1)


def forecast_chart(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    pollutant: str,
    *,
    selected: int,
    past: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Số đo đến hiện tại, dự báo tương lai và dự báo cũ đã tới giờ đích.

    Điểm của mốc ``selected`` được vẽ nổi, hai mốc còn lại mờ đi.

    ``past`` chứa dự báo đã phát hành từ ngày bắt đầu phát lại.
    Số đo bị nghi lỗi trong ``history`` được khoanh lại.
    """
    color = pollutant_color(pollutant)
    now = history["time"].iloc[-1]
    current = float(history[pollutant].iloc[-1])
    rows = forecast[forecast["pollutant"] == pollutant].sort_values("horizon")
    times = [now, *(now + pd.to_timedelta(rows["horizon"], unit="h"))]

    def pairs(xs: Any, ys: Any) -> list[list[Any]]:
        return [[x.isoformat(), chart_value(y)] for x, y in zip(xs, ys, strict=True)]

    def point(horizon: int, pair: list[Any]) -> dict[str, Any]:
        if horizon == selected:
            return {
                "value": pair,
                "symbolSize": 16,
                "itemStyle": {"borderColor": theme("textColor"), "borderWidth": 2},
                "label": {"fontSize": 16, "fontWeight": 700},
            }
        return {"value": pair, "symbolSize": 7, "label": {"color": theme("grayColor")}}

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
    ]
    # Khoảng dao động chỉ có ở từng mốc, nên vẽ thành vạch đứng thay vì vùng liền.
    for t, horizon, low, high in zip(times[1:], rows["horizon"], rows["low"], rows["high"], strict=True):
        series.append(
            {
                "type": "line",
                "name": ui.BAND,
                "data": pairs([t, t], [low, high]),
                "showSymbol": False,
                "silent": True,
                "tooltip": {"show": False},
                "itemStyle": {"color": color, "opacity": 0.45},
                "lineStyle": {"color": color, "width": 8 if horizon == selected else 5, "opacity": 0.35, "cap": "round"},
                "z": 3,
            }
        )
    series.append(
        {
            "type": "line",
            "name": "Dự báo",
            # Điểm đầu nối với số đo hiện tại nên không có nhãn hay chấm.
            "data": [
                {"value": [now.isoformat(), chart_value(current)], "symbolSize": 0, "label": {"show": False}},
                *map(point, rows["horizon"], pairs(times[1:], rows["value"])),
            ],
            "symbol": "circle",
            "symbolSize": 9,
            "itemStyle": {"color": color},
            # Nét đứt: model chỉ dự báo ở từng mốc, đoạn giữa hai mốc chỉ để nối.
            "lineStyle": {"color": color, "width": 1.5, "type": "dashed", "opacity": 0.6},
            "label": {
                "show": True,
                "formatter": "%.0f",
                "position": "top",
                "color": theme("textColor"),
                "fontWeight": 600,
            },
            "z": 4,
        }
    )
    if past is not None and len(past):
        previous = past.loc[
            past.pollutant.eq(pollutant) & past.horizon.eq(selected)
        ].copy()
        previous["target"] = previous.issued_at + pd.to_timedelta(previous.horizon, unit="h")
        grid = pd.date_range(max(now - pd.Timedelta(hours=24), history["time"].iloc[0]), now, freq="h")
        previous = previous.set_index("target")
        values = previous["value"].reindex(grid)
        if values.notna().any():
            series.append({
                "type": "line", "name": "Dự báo trước đó",
                "data": pairs(grid, values), "symbol": "circle", "symbolSize": 5,
                "showSymbol": True, "itemStyle": {"color": color},
                "lineStyle": {"color": color, "width": 1.5, "type": "dotted"},
            })
    odd = [item for item in ui.anomalies(history) if item["name"] == POLLUTANTS[pollutant]]
    if odd:
        series.append(
            {
                "type": "scatter",
                "name": "Bất thường",
                "data": [
                    {
                        "value": [item["time"].isoformat(), round(float(item["value"]), 1)],
                        "label": {"formatter": "Nghi lỗi" if item["confirmed"] else "Cần kiểm tra"},
                    }
                    for item in odd
                ],
                "symbolSize": 16,
                "itemStyle": {
                    "color": "transparent",
                    "borderColor": theme("yellowColor"),
                    "borderWidth": 2.5,
                },
                "label": {
                    "show": True,
                    "position": "top",
                    "color": theme("yellowColor"),
                    "fontWeight": 600,
                },
                "z": 5,
            }
        )
    return {
        "legend": {**LEGEND, "data": list(dict.fromkeys(s["name"] for s in series if s["type"] == "line"))},
        "grid": {"left": 8, "right": 20, "top": 52, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.0f µg/m³"},
        "xAxis": {
            "type": "time",
            "splitLine": {"show": False},
            "axisLabel": {
                "formatter": {"month": "{dd}/{MM}", "day": "{dd}/{MM}", "hour": "{HH}:{mm}"},
                "hideOverlap": True,
            },
        },
        "yAxis": {"type": "value", "min": 0},
        "series": series,
    }


def cleaning_chart(raw: pd.DataFrame, cleaned: pd.DataFrame, name: str) -> dict[str, Any]:
    """Số đo của một biến trước (vàng, nét đứt) và sau khi làm sạch (nét liền)."""

    def line(label: str, rows: pd.DataFrame, color: str, style: str) -> dict[str, Any]:
        return {
            "type": "line",
            "name": label,
            "data": [[t.isoformat(), chart_value(v)] for t, v in zip(rows["time"], rows[name], strict=True)],
            "symbolSize": 5,
            "itemStyle": {"color": color},
            "lineStyle": {"color": color, "width": 2, "type": style},
        }

    return {
        "legend": {**LEGEND, "data": ["Trước", "Sau"]},
        "grid": {"left": 8, "right": 20, "top": 44, "bottom": 8, "containLabel": True},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "xAxis": {
            "type": "time",
            "splitLine": {"show": False},
            "axisLabel": {"formatter": {"month": "{dd}/{MM}", "day": "{dd}/{MM}", "hour": "{HH}:{mm}"}, "hideOverlap": True},
        },
        "yAxis": {"type": "value"},
        "series": [
            line("Trước", raw, theme("yellowColor"), "dashed"),
            line("Sau", cleaned, theme("textColor"), "solid"),
        ],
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
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "%.0f µg/m³"},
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
                        "label": {
                            "position": "top" if rows[h] >= 0 else "bottom",
                            # Chữ viết sẵn để dùng dấu phẩy thập phân như phần còn lại của app.
                            "formatter": ui.number(rows[h], digits) + ("" if as_r2 else "%"),
                        },
                    }
                    for h in horizons
                ],
                "itemStyle": {"color": pollutant_color(pollutant)},
                "label": {"show": True, "color": theme("textColor")},
            }
        )
    return {
        "legend": {**LEGEND, "data": list(POLLUTANTS.values())},
        "grid": {"left": 8, "right": 12, "top": 52, "bottom": 8, "containLabel": True},
        "tooltip": {"show": False},  # Nhãn trên cột đã ghi giá trị
        "xAxis": {"type": "category", "data": [f"{h} giờ" for h in horizons]},
        "yAxis": {"type": "value", "boundaryGap": ["15%", "5%"], "minInterval": 0 if as_r2 else 1, "axisLabel": {"formatter": "{value}" if as_r2 else "{value}%"}},
        "series": series,
    }
