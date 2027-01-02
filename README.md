<div align="center">

# AirGuard HCMC

**Dự báo PM2.5, NO₂ và O₃ tại 6 trạm quan trắc ở TP.HCM.**

Đồ án môn Machine Learning. Từ 24 giờ gần nhất của số đo tại trạm và dữ liệu thời tiết, hệ thống dự báo ba chất ô nhiễm ở các mốc **1, 6 và 24 giờ**, kèm khoảng dao động và cảnh báo số đo bất thường.

![Python](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-f7931e?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-X%E1%BB%AD%20l%C3%BD%20d%E1%BB%AF%20li%E1%BB%87u-150458?logo=pandas&logoColor=white)

</div>

| Thành viên | Phụ trách | Công việc cụ thể |
| --- | --- | --- |
| **Quân** | **Data Engineering & Baseline Modeling**<br>Dữ liệu đầu vào và mô hình tham chiếu. | Data Processing<br>Data Cleaning và Anomaly Detection<br>Feature Engineering<br>Train / Validation / Test Split<br>Persistence và Same-hour Baseline<br>Linear Regression |
| **Long** | **Tree-based & Multi-task Learning**<br>Mô hình Machine Learning chính. | Decision Tree Regression<br>Random Forest Multi-task<br>Random Forest Single-task<br>Hyperparameter Tuning<br>Feature Importance<br>Prediction Interval cho Random Forest<br>What-if Prediction |
| **Hoàng Anh** | **Alternative Models & Evaluation System**<br>Các mô hình đối chiếu và hệ thống đánh giá kết quả. | Ridge Regression<br>Lasso Regression<br>Support Vector Regression (SVR)<br>Evaluation Framework<br>Tổng hợp Predictions và Metrics<br>Kết nối kết quả thực nghiệm với Dashboard |

## Mục lục

- [Tổng quan](#tổng-quan)
- [Trạng thái](#trạng-thái)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Kiến trúc](#kiến-trúc)
- [Công nghệ](#công-nghệ)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Kiểm thử](#kiểm-thử)
- [Tài liệu](#tài-liệu)
- [Nguồn dữ liệu](#nguồn-dữ-liệu)

## Tổng quan

Mỗi lần dự báo cho một trạm gồm **9 giá trị**: 3 chất × 3 mốc. Đồ án so sánh, tại mỗi mốc, **một Random Forest đa nhiệm** dự báo đồng thời ba chất với **ba Random Forest đơn nhiệm**, mỗi model một chất. Câu hỏi cần trả lời: khi dự báo càng xa, học chung giúp giảm sai số cho chất nào?

![Màn hình Dự báo: ba thẻ nồng độ, biểu đồ 24 giờ qua kèm dự báo và phần tóm tắt](docs/assets/man-hinh/01-du-bao.png)

| Màn hình | Dùng để |
| --- | --- |
| **1. Dự báo** | Chọn trạm, thời điểm và mốc để xem dự báo ba chất, khoảng dao động 80% và cảnh báo số đo. |
| **2. Phát lại** | Cho dữ liệu cũ chạy từng giờ, so dự báo với số thật và xem sai số tích lũy. |
| **3. So sánh model** | So MAE, RMSE, R² giữa các model và mức học chung tốt hơn học riêng. |
| **4. Thử tay** | Xem bài trình bày sáu chặng xử lý, chạy như video trên một ngày đo mô phỏng. |

Ảnh và chức năng đánh số của từng màn hình: [docs/01_man_hinh_va_chuc_nang.md](docs/01_man_hinh_va_chuc_nang.md).

## Trạng thái

- **Dữ liệu và baseline** đã có pipeline tái tạo mẫu chung, bộ chuẩn hóa chỉ học từ Train và hai cách dự báo đối chiếu. Mốc chia tuần tự theo thời gian hiện cho 4.517 Train / 2.676 Validation / 3.609 Test; file xử lý không lưu trong Git. Xem [quy ước và cách tái tạo](docs/03_quy_uoc_chia_tap.md#tái-tạo-và-kiểm-tra-dữ-liệu).
- **Mô hình cây** đã huấn luyện lại trên mốc chia mới, chọn cấu hình trên phần đầu Validation, hiệu chỉnh khoảng trên phần cuối và xuất cả RF thuần lẫn RF kết hợp baseline. RF kết hợp có MAE Test gộp trạm thấp hơn Persistence ở 9/9 cặp mốc–chất, nhưng chỉ 48/54 khi xét từng trạm; RF đa nhiệm thuần đạt 4/9. R² của RF kết hợp ở PM2.5 sau 6 và 24 giờ vẫn âm. Test đã được xem trong quá trình phát triển nên các chỉ số này là kết quả thực nghiệm, chưa phải đánh giá mù độc lập; xem [phương pháp và kết quả](docs/02_kien_truc_va_du_lieu.md#23-model).
- **Issue #6 của TV2** đã chọn và lưu RF học chênh lệch PM2.5 cho +6h/+24h bằng Validation; R² Test gộp lên 0,014/0,048, nhưng sai số ở 5% mức PM2.5 cao nhất tăng. Đối chứng 28 ngày tốt hơn trên Test nhưng kém trên Validation. Dashboard vẫn dùng `rf_blend` cho đến khi nhóm kiểm tra độc lập và quyết định tích hợp; xem [quyết định, số liệu và cách tái lập](docs/06_pm25_issue6.md).
- **Ridge, Lasso, SVR và đánh giá chung** đã chạy thật trên cùng 3.609 mẫu Test với mô hình cây và baseline. Không model nào thắng mọi nơi; học chung ba chất chỉ có RMSE thấp hơn học riêng ở 2/9 cặp mốc–chất. Xem [kết quả đánh giá](docs/02_kien_truc_va_du_lieu.md#24-đánh-giá).
- **Dashboard** dùng kết quả thật ở ba trang Dự báo, Phát lại và So sánh model. Thử tay đưa một ngày đo mô phỏng qua code và model thật.
- **Linear Regression** đã có trên trang So sánh model. Xem [cách nộp file](docs/02_kien_truc_va_du_lieu.md#thành-viên-1-nộp-linear-regression).

## Bắt đầu nhanh

Cần **Python 3.12** và [uv](https://docs.astral.sh/uv/). Mở PowerShell tại thư mục gốc:

```powershell
uv venv --python 3.12 .venv
uv pip install -e ".[app,dev,ml]"
```

File xử lý và model không có trong Git. Lần đầu, chạy [các lệnh tạo kết quả](docs/02_kien_truc_va_du_lieu.md#26-tạo-kết-quả-cho-dashboard) trước khi mở dashboard.

| Lệnh | Mục đích |
| --- | --- |
| `.venv\Scripts\python -m streamlit run app/streamlit_app.py` | Chạy dashboard, rồi mở http://localhost:8501 |
| `.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.port 8521` | Chạy ở cổng khác khi 8501 đang bận |
| `.venv\Scripts\python -m pytest -q` | Chạy kiểm thử |

## Kiến trúc

![Luồng dữ liệu từ HealthyAir và Open-Meteo qua xử lý, đặc trưng, huấn luyện, đánh giá đến bốn trang dashboard](docs/assets/data-flow.svg)

1. **Xử lý dữ liệu.** Đọc HealthyAir, ghép thời tiết Open-Meteo theo trạm và giờ, loại số đo nghi lỗi cảm biến nhưng giữ đỉnh ô nhiễm thật.
2. **Đặc trưng và chia tập.** Đặc trưng chỉ lấy từ dữ liệu đến giờ phát hành dự báo. Chia Train, Validation, Test theo thời gian và chuẩn hóa chỉ trên Train.
3. **Huấn luyện và đánh giá.** Mọi model được chấm trên cùng mẫu Test bằng MAE, RMSE, R². Khoảng dao động 80% tính từ sai số trên Validation.
4. **Dashboard.** Lấy mọi dữ liệu qua `app/utils/data.py`: đọc file kết quả. Trang Thử tay dùng bài trình bày dựng sẵn.

Chi tiết: [docs/02_kien_truc_va_du_lieu.md](docs/02_kien_truc_va_du_lieu.md).

## Công nghệ

| Thành phần | Công nghệ |
| --- | --- |
| Xử lý dữ liệu | Python 3.12, pandas, NumPy |
| Model | scikit-learn: Random Forest, Decision Tree, Linear Regression, Ridge, Lasso, SVR |
| Dashboard | Streamlit, ECharts |
| Kiểm thử | pytest, Streamlit AppTest |

## Cấu trúc thư mục

```text
airguard-hcmc/
├── app/
│   ├── streamlit_app.py   Điểm vào, khai báo 4 trang
│   ├── app_pages/         forecast, replay, compare, what_if
│   ├── journey/           Bài trình bày sáu chặng của trang Thử tay, dựng bằng build.py
│   └── utils/             data.py (cửa lấy dữ liệu), charts.py, ui.py
├── src/airguard/
│   ├── config.py          Trạm, chất, mốc dự báo, tên model, mức khoảng dao động
│   ├── journey.py         Tính lại sáu chặng của một dự báo, dùng khi dựng trang Thử tay
│   ├── data/              Đọc, ghép thời tiết, làm sạch, phát hiện bất thường
│   ├── features/          Đặc trưng, nhãn, chia tập, chuẩn hóa
│   ├── models/            Mốc đối chiếu, mô hình cây, hồi quy
│   └── evaluation/        MAE, RMSE, R², khoảng dao động
├── data/                  raw/ (CSV gốc, thời tiết) và processed/
├── models/                Model đã huấn luyện, không có trong Git
├── reports/               predictions.parquet, metrics.csv
├── notebooks/             Khám phá dữ liệu, bản chạy tay 10 dòng
├── tests/                 Kiểm thử dashboard và quy ước dữ liệu
└── docs/                  Tài liệu, sơ đồ và ảnh màn hình
```

## Kiểm thử

```powershell
.venv\Scripts\python -m pytest -q
```

Các bài kiểm thử mở cả bốn trang bằng Streamlit AppTest, kiểm tra nút và bộ chọn, và kiểm tra các quy ước dữ liệu: khoảng dao động bao quanh dự báo, số đo ở giờ hiện tại chưa bị kết luận là lỗi, mọi model được chấm trên cùng mẫu, sáu chặng của trang Thử tay ra đúng số đã lưu. Test dashboard cần các file kết quả đã tạo ở trên.

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| [01 · Màn hình và chức năng](docs/01_man_hinh_va_chuc_nang.md) | Ảnh từng màn hình, chức năng đánh số và cách đọc kết quả. |
| [02 · Kiến trúc và dữ liệu](docs/02_kien_truc_va_du_lieu.md) | Luồng xử lý, dữ liệu, model, đánh giá, file trao đổi và người phụ trách. |
| [03 · Quy ước chia tập](docs/03_quy_uoc_chia_tap.md) | Mốc chia, thứ tự đặc trưng và cách lấy mẫu chung. |
| [04 · Giải thích code phần hồi quy, đánh giá và dashboard](docs/04_giai_thich_code_tv3.md) | Luồng chạy, việc của từng hàm và câu hỏi thường gặp. |
| [07 · Đánh giá mở rộng 2022](docs/07_danh_gia_2022.md) | Điểm hai kỳ trên bốn trạm, kiểm chứng RF mới cho PM2.5 và đề xuất. |

## Nguồn dữ liệu

- **[HealthyAir](https://data.mendeley.com/datasets/pk6tzrjks8/1)**: số đo theo giờ tại 6 trạm ở TP.HCM, từ 02/2021 đến 06/2022. [CSV gốc](data/raw/healthyair/Air_Quality_Ho_Chi_Minh_City.csv) thuộc phiên bản 1 của Rajnish Rakholia, Quan Le, Bang Ho, Khue Vu và Ricardo Simon (2022), phát hành theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)**: thời tiết lịch sử, tải theo tọa độ và thời gian của từng trạm vào `data/raw/open_meteo/`.

Giao diện tham khảo `forecasting-app` trong [streamlit/demos](https://github.com/streamlit/demos).
