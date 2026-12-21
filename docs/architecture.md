# Kiến trúc AirGuard HCMC

Tài liệu này mô tả cấu trúc thư mục, luồng dữ liệu và các file đi qua từng bước. **Backend (src/airguard/) chưa được viết.** Giao diện hiện đọc số liệu minh họa từ `app/utils/mock.py`, nên mọi con số trên trang chỉ để xem bố cục.

## Cấu trúc thư mục

```text
airguard-hcmc/
├── app/                      # Giao diện Streamlit
│   ├── streamlit_app.py      # Điểm vào, khai báo 4 trang
│   ├── app_pages/            # forecast, replay, compare, what_if
│   ├── utils/                # data.py (cửa duy nhất lấy dữ liệu), mock.py, charts.py, ui.py
│   └── static/
├── src/airguard/             # Backend: xử lý, model, đánh giá
│   ├── config.py             # Trạm, chất, mốc dự báo, tên model
│   ├── data/                 # load, weather, clean, anomalies
│   ├── features/             # build (đặc trưng, nhãn), split (chia tập, chuẩn hóa)
│   ├── models/               # baselines, trees, linear
│   └── evaluation/           # metrics, intervals
├── data/
│   ├── raw/healthyair/       # CSV gốc, giữ nguyên
│   ├── raw/open_meteo/       # Thời tiết tải về
│   └── processed/            # observations.parquet
├── models/                   # Model đã huấn luyện
├── reports/                  # predictions.parquet, metrics.csv
├── notebooks/                # Khám phá dữ liệu
├── tests/
└── docs/architecture.md
```

## Luồng dữ liệu

```mermaid
flowchart LR
    R["CSV HealthyAir"] --> D["data"]
    W["Open-Meteo"] --> D
    D --> F["features"]
    F --> M["models"]
    M --> E["evaluation"]
    E --> FI["Tệp: data/processed, reports, models"]
    FI --> U["app/utils/data.py"]
    U --> P1["Trang Dự báo"]
    U --> P2["Trang Phát lại"]
    U --> P3["Trang So sánh"]
    U --> P4["Trang Thử tay"]
```

## Các file truyền giữa các bước

| File | Tạo bởi | Dùng bởi | Cột |
|---|---|---|---|
| `data/processed/observations.parquet` | data | app (observations, history) | `station`, các cột OBSERVATION_COLUMNS: `time`, `pm25`, `no2`, `o3`, `temperature`, `humidity`, `wind_speed`, `rain`, `anomaly`, `anomaly_reason` |
| `reports/predictions.parquet` | evaluation | app (forecasts, forecast_at) | `station`, các cột FORECAST_COLUMNS: `issued_at`, `horizon`, `pollutant`, `value`, `low`, `high`, `baseline` |
| `reports/metrics.csv` | evaluation | app (metrics) | Đúng METRIC_COLUMNS: `station`, `model`, `horizon`, `pollutant`, `mae`, `rmse`, `r2`, `coverage`, `n` |

Ghi chú:
- Trang Thử tay không đọc bảng có sẵn: `what_if` gọi thẳng model đã lưu trong `models/`.
- `station` là mã trạm (0 nghĩa là gộp mọi trạm). Hai file parquet cần thêm cột này, `observations.parquet` và `predictions.parquet` đều chứa nhiều trạm.
- `anomaly` là khóa của chất bị nghi lỗi cảm biến, chuỗi rỗng nếu bình thường.
- `coverage` chỉ có ở model chính.
- Tên cột lấy từ `app/utils/data.py`. Nếu đổi tên, phải sửa cả file đó.

## Ai phụ trách file nào

| Thành viên | Thư mục và file |
|---|---|
| 1 · Dữ liệu và mô hình cơ sở | `src/airguard/data/`, `src/airguard/features/`, `src/airguard/models/baselines.py`, `data/processed/observations.parquet` |
| 2 · Mô hình cây và học đa nhiệm | `src/airguard/models/trees.py`, mô hình cây trong `models/` |
| 3 · Hồi quy và trực quan hóa | `src/airguard/models/linear.py`, `src/airguard/evaluation/`, `reports/`, `app/` |

## Gắn dữ liệu thật

Giao diện không cần sửa khi có kết quả thật. Chỉ làm các bước sau:

1. Mở `app/utils/data.py`.
2. Trong 4 hàm `observations`, `forecasts`, `metrics`, `what_if`, thay phần `mock.*` bằng code đọc file tương ứng (xem bảng trên); riêng `what_if` nạp model từ `models/`. Giữ nguyên chữ ký hàm và `[COLUMNS]` ở cuối để đúng tên cột.
3. Đặt `IS_MOCK = False`.

Không sửa các trang trong `app/app_pages/` khi làm bước này. Các hàm lọc phía dưới (`issue_times`, `history`, `forecast_at`) không cần sửa.

## Việc để sau

Các điểm dữ liệu cần thành viên 1 xử lý trước khi viết pipeline:

- Cột `date` của HealthyAir có dạng ngày-tháng-năm (`%d-%m-%Y %H:%M`). Nếu để pandas tự đoán, ngày sẽ bị đảo với tháng. Cần truyền định dạng tường minh.
- Trạm 1 chỉ có 2.227/7.892 dòng đủ ba chất, dòng cuối là 09/10/2021.
- Trạm 5 có 2.523/7.431 dòng đủ ba chất, dòng cuối là 27/07/2021. Nếu tập Test nằm ở năm 2022 thì khi học chung sẽ không có mẫu kiểm thử ở hai trạm này. Nhóm cần chọn cách xử lý (ví dụ: học riêng theo trạm, hoặc đổi mốc cắt) và ghi vào báo cáo.
