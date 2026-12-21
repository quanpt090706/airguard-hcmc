# 2. Kiến trúc và dữ liệu

Tài liệu này mô tả luồng xử lý, các quy ước đã chốt và file trao đổi giữa các bước. **Backend trong `src/airguard/` chưa được viết.** Các mục có nhãn _Cần cập nhật_ là khung chung: thành viên phụ trách điền chi tiết khi làm xong phần đó (cách làm, tham số đã chọn, kết quả, hình minh họa).

## 2.1 Luồng xử lý

![Luồng dữ liệu từ HealthyAir và Open-Meteo qua xử lý, đặc trưng, huấn luyện, đánh giá đến bốn trang dashboard](assets/data-flow.svg)

| Bước | Thư mục | Đầu ra |
| --- | --- | --- |
| Xử lý dữ liệu | `src/airguard/data/` | `data/processed/observations.parquet` |
| Đặc trưng và chia tập | `src/airguard/features/` | Bảng mẫu Train, Validation, Test |
| Huấn luyện | `src/airguard/models/` | Model đã lưu trong `models/` |
| Đánh giá | `src/airguard/evaluation/` | `reports/predictions.parquet`, `reports/metrics.csv` |
| Dashboard | `app/` | Chỉ đọc các file trên qua `app/utils/data.py` |

## 2.2 Dữ liệu

_Cần cập nhật · Thành viên 1_

**Đã chốt:**
- Ghép HealthyAir với thời tiết Open-Meteo theo trạm và giờ.
- Điền đầu vào thiếu bằng giá trị gần nhất trước đó. **Không điền nhãn** dự báo bị thiếu, các mẫu đó bị bỏ.
- Loại số đo nghi lỗi cảm biến, **giữ đỉnh ô nhiễm thật**.
- Đặc trưng chỉ dùng dữ liệu đến giờ phát hành dự báo, gồm 24 giờ gần nhất của số đo và thời tiết, giờ trong ngày và mã trạm.
- Chia Train, Validation, Test **theo thời gian**. Bỏ mẫu có nhãn rơi sang tập kế tiếp. Chuẩn hóa chỉ học trên Train.

**Các điểm đã biết của HealthyAir:**
- Cột `date` có dạng ngày-tháng-năm (`%d-%m-%Y %H:%M`). Nếu để pandas tự đoán, ngày sẽ bị đảo với tháng. Cần truyền định dạng tường minh.
- Trạm 1 chỉ có 2.227/7.892 dòng đủ ba chất, dòng cuối là 09/10/2021.
- Trạm 5 có 2.523/7.431 dòng đủ ba chất, dòng cuối là 27/07/2021. Nếu tập Test nằm ở năm 2022 thì hai trạm này không có mẫu kiểm thử khi học chung. Nhóm cần chọn cách xử lý (ví dụ: đổi mốc cắt, hoặc báo cáo riêng hai trạm này) và ghi lại ở đây.

**Phần cần điền:** số dòng trước và sau làm sạch, quy tắc phát hiện số đo lỗi kèm ví dụ, mốc cắt Train, Validation, Test, danh sách đặc trưng.

## 2.3 Model

_Cần cập nhật · Thành viên 1, 2, 3 theo bảng ở mục 2.7_

**Đã chốt:**
- Model chính là **Random Forest đa nhiệm**: mỗi mốc 1, 6, 24 giờ có một model dự báo cùng lúc ba chất.
- So với **ba Random Forest đơn nhiệm** dùng cùng mẫu và cùng đặc trưng.
- Các model đối chiếu: giữ số hiện tại, số cùng giờ của ngày gần nhất, cây quyết định đa nhiệm, Linear Regression, Ridge, Lasso, SVR. Tên hiển thị khai báo trong `MODELS` ở `src/airguard/config.py`.
- Tham số chỉ được chọn trên Validation.

**Phần cần điền:** tham số đã thử và đã chọn của từng model, thời gian huấn luyện, mức quan trọng của đặc trưng.

## 2.4 Đánh giá

_Cần cập nhật · Thành viên 3_

**Đã chốt:**
- Mọi model được chấm trên **cùng mẫu Test**, theo từng chất và từng mốc, bằng **MAE, RMSE và R²**.
- **Khoảng dao động 80%** tính từ sai số trên Validation, rồi kiểm tra trên Test xem giá trị thật nằm trong khoảng bao nhiêu phần trăm. Mức 80% khai báo ở `INTERVAL_LEVEL` trong `src/airguard/config.py`, dashboard và phần đánh giá cùng dùng con số này.
- Model chính phải có sai số thấp hơn cách **giữ số hiện tại**. Nếu không, phải ghi rõ và giải thích.

**Phần cần điền:** bảng kết quả theo chất và mốc, mức học chung tốt hơn học riêng, phân tích sai số theo trạm và giờ trong ngày.

## 2.5 File trao đổi giữa các bước

| File | Tạo bởi | Dùng bởi | Cột |
| --- | --- | --- | --- |
| `data/processed/observations.parquet` | data | app (observations, history) | `station`, các cột OBSERVATION_COLUMNS: `time`, `pm25`, `no2`, `o3`, `temperature`, `humidity`, `wind_speed`, `rain`, `anomaly`, `anomaly_reason` |
| `reports/predictions.parquet` | evaluation | app (forecasts, forecast_at) | `station`, các cột FORECAST_COLUMNS: `issued_at`, `horizon`, `pollutant`, `value`, `low`, `high`, `baseline` |
| `reports/metrics.csv` | evaluation | app (metrics) | Đúng METRIC_COLUMNS: `station`, `model`, `horizon`, `pollutant`, `mae`, `rmse`, `r2`, `coverage`, `n` |

- `station` là mã trạm, 0 nghĩa là gộp mọi trạm. Hai file parquet chứa nhiều trạm nên cần thêm cột này.
- `anomaly` là khóa của chất bị nghi lỗi cảm biến, chuỗi rỗng nếu bình thường.
- `predictions.parquet` chỉ chứa các giờ phát hành thuộc **tập Test**, vì dashboard cho chọn ngày theo file này.
- `low`, `high` là hai cận của khoảng 80%. `baseline` là dự báo của cách giữ số hiện tại.
- `coverage` chỉ có ở model chính.
- Trang Thử tay không đọc bảng có sẵn: `what_if` gọi thẳng model đã lưu trong `models/`.
- Tên cột lấy từ `app/utils/data.py`. Nếu đổi tên, phải sửa cả file đó.

## 2.6 Gắn kết quả thật vào dashboard

Không cần sửa các trang trong `app/app_pages/`:

1. Mở `app/utils/data.py`.
2. Trong 4 hàm `observations`, `forecasts`, `metrics`, `what_if`, thay phần `mock.*` bằng code đọc file tương ứng ở mục 2.5. Riêng `what_if` nạp model từ `models/`. Giữ nguyên chữ ký hàm và `[COLUMNS]` ở cuối để đúng tên cột.
3. Đặt `IS_MOCK = False`.
4. Chạy `pytest`, rồi chụp lại ảnh màn hình cho [docs/01](01_man_hinh_va_chuc_nang.md).

Các hàm lọc phía dưới (`issue_times`, `history`, `forecast_at`) không cần sửa.

## 2.7 Ai phụ trách file nào

| Thành viên | Thư mục và file | Cập nhật docs |
| --- | --- | --- |
| 1 · Dữ liệu và mô hình cơ sở | `src/airguard/data/`, `src/airguard/features/`, `src/airguard/models/baselines.py`, `data/processed/observations.parquet` | 2.2, phần mốc đối chiếu và Linear Regression ở 2.3 |
| 2 · Mô hình cây và học đa nhiệm | `src/airguard/models/trees.py`, mô hình cây trong `models/` | Phần cây và Random Forest ở 2.3 |
| 3 · Hồi quy, đánh giá và dashboard | `src/airguard/models/linear.py`, `src/airguard/evaluation/`, `reports/`, `app/` | Phần Ridge, Lasso, SVR ở 2.3, mục 2.4, ảnh ở docs/01 |
