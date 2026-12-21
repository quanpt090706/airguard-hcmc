# AirGuard HCMC

Đồ án Machine Learning dự báo nồng độ **PM2.5, NO₂ và O₃ tại TP.HCM** trước **1, 3, 6, 12 và 24 giờ** từ dữ liệu quan trắc và thời tiết. Mỗi lần dự báo tại một trạm cho 15 giá trị, tương ứng với 3 chất và 5 mốc thời gian.

Ở mỗi mốc, nhóm sẽ so sánh **một Random Forest dự báo đồng thời ba chất (Multitask)** với **ba Random Forest dự báo riêng từng chất (Single-task)**. Khi dự báo xa hơn, việc học chung giúp cải thiện độ chính xác cho chất nào?

## Nguồn dữ liệu

- **[HealthyAir](https://data.mendeley.com/datasets/pk6tzrjks8/1)** cung cấp số đo chất lượng không khí tại TP.HCM. [CSV gốc](data/raw/healthyair/Air_Quality_Ho_Chi_Minh_City.csv) được giữ nguyên từ phiên bản 1 của Rajnish Rakholia, Quan Le, Bang Ho, Khue Vu và Ricardo Simon (2022), Mendeley Data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)** cung cấp dữ liệu thời tiết lịch sử. Thành viên 1 sẽ viết script tải dữ liệu theo tọa độ và thời gian quan trắc của từng trạm, lưu vào `data/raw/open_meteo/`.

## Quy trình dự kiến

```mermaid
flowchart TD
    A["Thu thập và khám phá dữ liệu"] --> B["Làm sạch và ghép theo trạm, giờ"]
    B --> C["Tạo đặc trưng, nhãn cho 5 mốc và chia tập theo thời gian"]
    C --> D["Dự báo duy trì và hồi quy tuyến tính"]
    C --> E["Cây quyết định và Random Forest đơn nhiệm, đa nhiệm"]
    D --> F["Đánh giá theo từng chất và mốc dự báo"]
    E --> F
    F --> G["Phân tích sai số và xây dựng dashboard"]
```

Nhóm sẽ kiểm tra toàn bộ quy trình ở mốc 1 giờ trước khi mở rộng sang bốn mốc còn lại. Với mỗi chất và mỗi mốc, nhóm so sánh **MAE, RMSE và R²** trên cùng mẫu kiểm thử. Mốc đối chiếu là dự báo giữ nguyên số đo hiện tại.

## Phân công dự kiến

| Thành viên | Công việc |
|---|---|
| 1 · Dữ liệu và mô hình cơ sở | Thu thập, khám phá, làm sạch và ghép dữ liệu. Tạo đặc trưng và nhãn cho 5 mốc, chia tập theo thời gian. Triển khai dự báo duy trì và Linear Regression. |
| 2 · Mô hình cây và học đa nhiệm | Huấn luyện và tinh chỉnh Decision Tree, Random Forest. So sánh học riêng với học chung ở từng mốc và phân tích mức độ quan trọng của đặc trưng. |
| 3 · Hồi quy và trực quan hóa | Huấn luyện Ridge và Lasso, chọn hệ số điều chuẩn và phân tích tác động của L2 và L1. Tổng hợp kết quả, phân tích sai số theo trạm và thời gian, xây dựng dashboard. |

Cả nhóm thống nhất định dạng dữ liệu, cách chia tập và tiêu chí đánh giá. Mỗi thành viên kiểm thử và đánh giá mô hình mình phụ trách ở cả 5 mốc, viết báo cáo cho phần của mình.


## Chạy giao diện

Chạy trên Windows bằng PowerShell, từ thư mục gốc của repo:

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[app,dev]"
.venv\Scripts\python -m streamlit run app/streamlit_app.py
.venv\Scripts\python -m pytest
```

Các con số trên giao diện hiện là **minh họa**, chưa phải kết quả thật của model. Cấu trúc thư mục, luồng dữ liệu và việc cần làm tiếp xem [docs/architecture.md](docs/architecture.md).

Giao diện dựa trên forecasting-app trong [streamlit/demos](https://github.com/streamlit/demos) (repo này không có file giấy phép).
