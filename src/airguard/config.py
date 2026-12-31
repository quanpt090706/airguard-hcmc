"""Hằng số dùng chung cho phần xử lý, model và giao diện."""

from __future__ import annotations

from dataclasses import dataclass

UNIT = "µg/m³"
HORIZONS = (1, 6, 24)  # Dự báo trước bao nhiêu giờ
HISTORY_HOURS = 24  # Số giờ gần nhất dùng làm đầu vào
# Đầu Train, Validation, Test và mốc kết thúc loại trừ, theo giờ TP.HCM.
PERIODS = ("2021-02-23", "2021-05-07", "2021-06-01", "2021-07-28")
TEMPORAL_PERIOD = ("2022-04-01", "2022-06-22")  # Kỳ đánh giá riêng, biên cuối loại trừ
INTERVAL_LEVEL = 0.8  # Khoảng dao động chứa giá trị thật khoảng 80% số lần


@dataclass(frozen=True)
class Station:
    id: int
    name: str
    latitude: float
    longitude: float

    @property
    def label(self) -> str:
        return f"Trạm {self.id} · {self.name}"


# Tọa độ lấy từ Bảng 1 của bài mô tả HealthyAir (PMC9720438).
STATIONS = {
    s.id: s
    for s in (
        Station(1, "Thủ Đức", 10.86994333, 106.7960143),
        Station(2, "Bình Tân", 10.74097081, 106.6171323),
        Station(3, "Tân Phú", 10.81621227, 106.6204143),
        Station(4, "Bình Thạnh", 10.81584553, 106.7174282),
        Station(5, "Quận 3", 10.77636612, 106.6878094),
        Station(6, "Quận 10", 10.78047163, 106.6594579),
    )
}
ALL_STATIONS = 0  # Mã dùng trong bảng kết quả cho dòng gộp mọi trạm

# Khóa là tên cột trong các bảng, giá trị là tên hiển thị.
POLLUTANTS = {"pm25": "PM2.5", "no2": "NO₂", "o3": "O₃"}

MULTI_TASK = "rf_multi"
SINGLE_TASK = "rf_single"
PERSISTENCE = "persistence"
MODELS = {
    MULTI_TASK: "Random Forest chung",
    SINGLE_TASK: "Random Forest riêng",
    "rf_blend": "RF kết hợp baseline",
    "tree_multi": "Cây quyết định",
    "svr": "SVR",
    "ridge": "Ridge",
    "lasso": "Lasso",
    "linear": "Linear",
    "same_hour": "Số cùng giờ ngày gần nhất",
    PERSISTENCE: "Giữ số hiện tại",
}
