# 2. Kiến trúc và dữ liệu

Tài liệu này mô tả luồng xử lý, các quy ước đã chốt và file trao đổi giữa các bước. Đã có bước xử lý dữ liệu trong `src/airguard/data/` và tạo đặc trưng, nhãn, chia tập trong `src/airguard/features/`. Các mục có nhãn _Cần cập nhật_ sẽ được bổ sung khi hoàn thành từng phần.

## 2.1 Luồng xử lý

![Luồng dữ liệu từ HealthyAir và Open-Meteo qua xử lý, đặc trưng, huấn luyện, đánh giá đến bốn trang dashboard](assets/data-flow.svg)

| Bước | Thư mục | Đầu ra |
| --- | --- | --- |
| Xử lý dữ liệu | `src/airguard/data/` | `data/processed/observations.parquet` |
| Đặc trưng và chia tập | `src/airguard/features/` | `data/processed/samples.parquet`, `data/processed/metadata.json` |
| Huấn luyện | `src/airguard/models/` | Model đã lưu trong `models/` |
| Đánh giá | `src/airguard/evaluation/` | `reports/predictions.parquet`, `reports/metrics.csv` |
| Dashboard | `app/` | Chỉ đọc các file trên qua `app/utils/data.py` |

## 2.2 Dữ liệu

**Đã chốt:**
- Ghép HealthyAir với thời tiết Open-Meteo theo trạm và giờ.
- Điền đầu vào thiếu bằng giá trị gần nhất trước đó. **Không điền nhãn** dự báo bị thiếu, các mẫu đó bị bỏ.
- Loại số đo nghi lỗi cảm biến, **giữ đỉnh ô nhiễm thật**.
- Đặc trưng chỉ dùng dữ liệu đến giờ phát hành dự báo, gồm 24 giờ gần nhất của số đo và thời tiết, giờ trong ngày và mã trạm.
- Chia Train, Validation, Test **theo thời gian**. Bỏ mẫu có nhãn rơi sang tập kế tiếp. Chuẩn hóa chỉ học trên Train.

### Đọc và ghép dữ liệu

Từ thư mục gốc, kích hoạt môi trường Python 3.12 theo README rồi chạy lần đầu với kết nối mạng.

```bash
uv pip install -e ".[app,dev,ml]"
python -m airguard.data.prepare --download
```

Lần sau dùng `python -m airguard.data.prepare` để chạy ngoại tuyến. Tham số và phản hồi gốc ở `data/raw/open_meteo/`. Bảng trung gian `data/processed/hourly_weather.parquet` giữ nguyên ô trống và số 0, chưa dùng làm `observations.parquet` cho dashboard. Hai thư mục dữ liệu sinh ra này được Git bỏ qua.

Đọc `date` theo `%d-%m-%Y %H:%M` và quy ước giờ địa phương `Asia/Ho_Chi_Minh`. CSV có 52.548 dòng và 0 khóa trạm–giờ trùng. Bổ sung 16.967 giờ vắng giữa đầu và cuối chuỗi của từng trạm tạo thành 69.515 dòng. [Bảng kiểm kê](../reports/data_quality.csv) đếm riêng các ô thiếu và số 0 trên dòng gốc.

| Trạm | Dòng gốc | Giờ vắng | Khoảng trống dài nhất (giờ) | Dòng đủ ba chất | Ngày cuối đủ ba chất |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 7.892 | 3.697 | 1.983 | 2.227 | 09/10/2021 |
| 2 | 9.357 | 2.232 | 240 | 9.357 | 21/06/2022 |
| 3 | 8.418 | 3.171 | 647 | 8.417 | 21/06/2022 |
| 4 | 9.951 | 1.638 | 173 | 9.915 | 21/06/2022 |
| 5 | 7.431 | 4.158 | 1.824 | 2.523 | 27/07/2021 |
| 6 | 9.499 | 2.071 | 208 | 9.499 | 21/06/2022 |

Tất cả trạm vẫn có dòng đến 21/06/2022. Dữ liệu [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api) ghép một-một theo trạm và giờ, khớp 100% tại cả sáu trạm. Bốn biến gồm nhiệt độ 2 m (°C), độ ẩm tương đối 2 m (%), gió 10 m (m/s) và `rain` (mm mưa lỏng cộng dồn trong giờ vừa qua). Trạm 1, 4, 5, 6 cùng ô lưới (10,75°B, 106,75°Đ), trạm 2, 3 cùng ô (10,75°B, 106,50°Đ). Đây là thời tiết tái phân tích, cần kiểm tra độ trễ nếu dùng dự báo trực tiếp.

### Căn cứ chọn mốc chia cho sáu trạm

Chia tuần tự theo thời gian để mô phỏng dự báo tương lai, theo [Hyndman và Athanasopoulos, Forecasting: Principles and Practice, chương 5](https://otexts.com/fpp3/toolbox.html#evaluating-point-forecast-accuracy). Không xáo trộn các giờ hay áp một tỷ lệ phần trăm cố định. Giữ Test 01/06–27/07 để đánh giá cả sáu trạm; chuyển đầu Validation sang 07/05 để tăng Train nhưng vẫn còn hai đoạn Validation đủ dùng cho chọn model và hiệu chỉnh khoảng. Mẫu sơ bộ cần đủ ba chất tại giờ phát và ba giờ đích (+1, +6, +24 giờ), tất cả cùng tập. Đây là lựa chọn theo độ phủ, chưa chứng minh tối ưu về sai số.

| Tập | Khoảng ngày năm 2021, kể cả hai đầu | Ngày lịch | Mẫu sơ bộ | Tỷ lệ mẫu |
| --- | --- | ---: | ---: | ---: |
| Train | 23/02 – 06/05 | 73 | 5.654 | 43,24% |
| Validation | 07/05 – 31/05 | 25 | 2.929 | 22,40% |
| Test | 01/06 – 27/07 | 57 | 4.493 | 34,36% |

Validation vẫn có cả sáu trạm. Giữ tháng 6 trong Test giúp trạm 1 có 204 mẫu sơ bộ thay vì 66 nếu chỉ dùng 01–27/07. Dừng ở 27/07 vì sau ngày đó trạm 5 hết nhãn đầy đủ. Nếu dùng Test quý II/2022, trạm 1 và 5 đều vắng mặt. [Bảng so sánh mốc cắt](../reports/sample_coverage.csv) dùng ngày kết thúc loại trừ.

Train dài thêm 864 mẫu so với mốc cũ, Test giữ nguyên. Mốc mới được chọn sau khi đã xem độ phủ dữ liệu và kết quả Test cũ, nên Test hiện tại không còn là phép đánh giá mù độc lập; không dùng MAE Test để chọn mốc. Bảng trên là số liệu sơ bộ trước khi kiểm tra lịch sử và làm sạch nhãn. [Số liệu sau lọc](#tập-mẫu-chung-và-chuẩn-hóa) dùng cho huấn luyện và đánh giá. Kết quả chỉ đại diện cho giai đoạn khảo sát; nếu muốn kết luận rộng hơn cần dữ liệu tương lai chưa dùng để thiết kế.

### Làm sạch và cảnh báo

Sau bước ghép, chạy `python -m airguard.data.quality`. Quy tắc học riêng cho từng chất từ [biến động tuyệt đối giữa hai giờ liền nhau trên Train](../reports/train_profile.csv). Tại giờ t, cảnh báo nếu mức tăng vượt phân vị 99,5%. Chỉ xác nhận nghi lỗi khi t+1 thuộc cùng tập và số đo quay về cách mức t−1 không quá phân vị 75% của biến động. Ví dụ PM2.5 tăng từ 17,47 lên 50,18 rồi về 19,49 µg/m³. Đỉnh kéo dài hoặc thiếu giờ sau chưa đủ để kết luận.

Giữ đủ 69.515 dòng và [gắn cờ 31 giờ nghi lỗi](../reports/cleaning_counts.csv), trong đó có 7 giờ ở giai đoạn thí nghiệm. [Thử trên Validation](../reports/cleaning_validation.csv) cho thấy điền thêm giờ thứ hai tăng sai số ở cả ba chất và chỉ thêm 17 giờ đủ đầu vào. Do đó chỉ điền tối đa 1 giờ trong cùng trạm.

- `observations.parquet` giữ nguyên số đo gốc và cờ hồi cứu. Khi tích hợp giao diện, dùng `observations_as_of` với ngưỡng Train để thay cờ tại giờ phát bằng cảnh báo tạm thời, kể cả khi đỉnh sau đó kéo dài. Nếu nhiều cờ, hiển thị chất đầu tiên theo thứ tự trong `POLLUTANTS`.
- `labels.parquet` lưu cả ba cờ riêng và che đúng ô nghi lỗi. Không điền giá trị thiếu cho nhãn.
- `inputs.parquet` giữ giá trị hiện tại và cột `previous_*` cho giờ trước đã kiểm tra. Tính lịch sử 23 giờ từ `previous_*` trên lưới liên tục của từng trạm. Chỉ lọc theo `ready` sau khi tạo đặc trưng. Cờ này chưa kiểm tra 9 nhãn hay Same-hour.

### Đặc trưng và nhãn

Sau khi làm sạch, chạy `python -m airguard.features.build` để tạo `data/processed/features.parquet`. [Thứ tự 63 cột X](03_quy_uoc_chia_tap.md#thứ-tự-đặc-trưng-dùng-chung) được định nghĩa bằng `FEATURE_COLUMNS`. Với mỗi biến, lấy giá trị tại t, các độ trễ 1, 3, 6, 12 giờ và trung bình của 3, 6, 24 điểm tính đến t. Cộng thêm giờ phát và 6 cột chỉ báo trạm. Mỗi cửa sổ phải đủ số điểm sau khi xử lý thiếu ở bước trước.

Tại mỗi khóa `(station, issued_at)`, lấy nhãn từ `labels.parquet` cùng trạm tại đúng t+1, t+6 và t+24 giờ. Mỗi mốc có ba cột theo thứ tự PM2.5, NO₂, O₃. Giữ nguyên NaN cho đến khi chọn tập mẫu chung. Các cột `ready`, khóa và nhãn đều nằm ngoài X.

[Bảng kiểm kê theo trạm](../reports/feature_coverage.csv) gồm toàn bộ thời gian quan trắc. Có 36.047 giờ đủ lịch sử và đầu vào hiện tại, trong đó 32.238 giờ đủ cả 9 nhãn.
### Tập mẫu chung và chuẩn hóa

Sau khi có cả `features.parquet` và `baselines.parquet`, chạy `python -m airguard.features.split`. Chỉ giữ giờ phát trong kỳ 23/02–27/07/2021. Với mỗi tập, bỏ giờ phát có nhãn xa nhất chạm hoặc vượt biên cuối, sau đó kiểm tra đủ lịch sử, 63 đặc trưng, 9 nhãn và 9 dự báo của từng baseline. Lịch sử đã biết trước giờ phát được phép đi qua biên đầu tập.

| Tập | Giờ theo trạm | Loại do vượt biên | Thiếu đầu vào | Thiếu nhãn | Thiếu baseline | Còn lại |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 10.367 | 144 | 4.882 | 824 | 0 | 4.517 |
| Validation | 3.600 | 144 | 638 | 142 | 0 | 2.676 |
| Test | 8.208 | 144 | 3.761 | 694 | 0 | 3.609 |

[Thống kê từng trạm](../reports/split_counts.csv) chỉ tính nguyên nhân đầu tiên khiến mỗi dòng bị loại. Tất cả 6 trạm đều có mẫu trong cả ba tập. Trạm 1 còn 93 mẫu Test nên cần trình bày số mẫu kèm kết quả từng trạm.

- `samples.parquet` chứa 10.802 dòng ở đơn vị gốc, sắp theo giờ phát rồi mã trạm. Cột `split` đánh dấu `train`, `validation`, `test`. Khóa duy nhất là `station, issued_at`.
- `metadata.json` lưu mốc chia, số mẫu, thứ tự các cột và tham số của bốn bộ `StandardScaler`. Một bộ dành cho X, một bộ cho ba nhãn tại mỗi mốc 1, 6, 24 giờ. Các bộ chuẩn hóa chỉ học từ 4.517 dòng Train.
- Dùng [hướng dẫn đọc mẫu](03_quy_uoc_chia_tap.md#lấy-x-và-y) để nạp lại các bộ chuẩn hóa. Khi chấm điểm, dùng giá trị gốc và ghép bằng khóa `station, issued_at, horizon, pollutant`.

## 2.3 Model

Phần cây và Random Forest đã có thí nghiệm tái tạo được. Linear Regression, Ridge, Lasso và SVR còn chờ các thành viên phụ trách hoàn thiện.

**Đã chốt:**
- Model chính là **Random Forest đa nhiệm**: mỗi mốc 1, 6, 24 giờ có một model dự báo cùng lúc ba chất.
- So với **ba Random Forest đơn nhiệm** dùng cùng mẫu và cùng đặc trưng.
- Các model đối chiếu: giữ số hiện tại, số cùng giờ của ngày gần nhất, cây quyết định đa nhiệm, Linear Regression, Ridge, Lasso, SVR. Tên hiển thị khai báo trong `MODELS` ở `src/airguard/config.py`.
- Tham số chỉ được chọn trên Validation.

### Hai mốc đối chiếu

Sau bước làm sạch, chạy `python -m airguard.models.baselines`. Cả hai cách dự báo đều dùng số đo gốc của cùng trạm và cùng chất, theo giờ TP.HCM. Không cần huấn luyện.

- `persistence` dùng số tại giờ phát t cho mọi mốc. Nếu số đo tại t bị thiếu thì dự báo của chất đó để trống.
- `same_hour` lấy số đo tại t+h−24 giờ. Nếu thiếu hoặc đã xác nhận nghi lỗi, lùi từng ngày đến khi gặp số hợp lệ cùng giờ đích. Không tìm được thì để trống. Với h = 24 và có số tại t, cả hai baseline đều dùng số đo tại t vì lúc đó chưa thể biết kết quả kiểm tra ở t+1.

Bảng trung gian `data/processed/baselines.parquet` có một dòng cho mỗi `(station, issued_at, horizon, pollutant, model)`. Cột `y_pred` ghi nồng độ dự báo (µg/m³), `source_time` ghi giờ quan trắc đã dùng. Dùng hai bảng `observations.parquet` và `labels.parquet` để giữ số hiện tại, đồng thời loại đúng các ô lịch sử nghi lỗi theo từng chất.

[Bảng kiểm kê baseline](../reports/baseline_coverage.csv) đếm số giờ phát theo trạm. Cột `both_complete` yêu cầu mỗi baseline có đủ 9 dự báo. Cột `uses_older_day` đếm giờ có ít nhất một dự báo Same-hour phải lùi thêm ngày. Khi đánh giá, chỉ lấy các khóa chung của tập đã chia. Trên dashboard, cột `baseline` lấy từ `persistence`.

### Cây quyết định và Random Forest · Thành viên 2

Sau khi tạo `samples.parquet` và `metadata.json` theo [quy ước chia tập](03_quy_uoc_chia_tap.md), chạy `python -m airguard.models.train_trees` tại thư mục gốc. Mã huấn luyện ở `src/airguard/models/trees.py` và `train_trees.py`. Lệnh tạo 3 cây đa nhiệm, 3 RF đa nhiệm và 9 RF đơn nhiệm; mỗi mốc 1, 6, 24 giờ dùng một model chung cho ba chất và một model riêng cho từng chất.

- Tất cả model học trên đúng 4.517 dòng Train, cùng 63 cột `FEATURE_COLUMNS`. Nhãn được chuẩn hóa bằng bộ `Y_h` học trên Train để ba chất có trọng số tương đương khi xây cây; dự báo được đổi về µg/m³ trước khi tính sai số. RF riêng dùng cùng các dòng và thứ tự X, chỉ lấy một cột nhãn.
- Cây thử 8 cấu hình `max_depth` và `min_samples_leaf`. RF thử 8 cấu hình độ sâu, số mẫu tối thiểu ở lá và tỷ lệ đặc trưng với 96 cây; hai cấu hình có MAE chuẩn hóa thấp nhất được huấn luyện lại với 320 cây. Cấu hình cuối chọn bằng MAE trên **1.151 mẫu đầu Validation**, lấy trung bình ba chất ở model đa nhiệm. `random_state=42`; không dùng Test để chọn tham số.
- Validation được tách theo thời gian: 1.151 mẫu có cả nhãn 24 giờ trước 16/05 để chọn model/trọng số; 141 mẫu sát biên bị bỏ khỏi hai bước đó; 1.384 mẫu từ 16/05 để hiệu chỉnh khoảng. Nửa độ rộng khoảng 80% là phân vị sai số tuyệt đối trên phần hiệu chỉnh, tính riêng cho từng mốc và chất theo hạng `ceil((n+1) × 0,8)`; cận dưới được chặn tại 0 µg/m³. Đây là khoảng sai số thực nghiệm; dữ liệu biến đổi theo thời gian nên không bảo đảm đúng 80% trên Test.
- Phương án `rf_blend` là dự báo **kết hợp**, không phải RF đa nhiệm thuần: với mỗi mốc và chất, thử RF chung hoặc riêng ghép với Persistence hoặc Same-hour theo 11 trọng số từ 0 đến 1. Chọn MAE thấp nhất trên 1.151 mẫu đầu Validation; kiểm tra sai số trên 1.384 mẫu cuối và Test. Toàn bộ lựa chọn, trọng số và sai số kiểm tra ghi ở [tree_blend_choices.csv](../reports/tree_blend_choices.csv). Mô hình RF gốc và hai baseline vẫn xuất riêng để so sánh công bằng.
- [tree_blend_uncertainty.csv](../reports/tree_blend_uncertainty.csv) ghi mức giảm MAE so với Persistence trên Test và khoảng 95% thực nghiệm bằng 2.000 lần lấy mẫu lại theo **ngày** (43 ngày có mẫu, seed 42). Ghép cặp dự báo theo trạm–giờ trước khi lấy mẫu lại. Đây là phép kiểm tra độ nhạy mô tả, không thay thế một tập Test tương lai độc lập.
- `models/` chứa 15 file Joblib và `tree_manifest.json` (tham số, trọng số kết hợp, phiên bản scikit-learn, số mẫu, thứ tự cột). Thư mục này bị Git bỏ qua và cần tạo lại ở máy chạy app. `data/processed/tree_predictions.parquet` chứa dự báo Validation và Test của ba loại cây, phương án kết hợp và hai baseline trên đúng tập mẫu chung; file cũng không đưa lên Git.
- [Lượt thử tham số](../reports/tree_tuning.csv), [mức quan trọng của đặc trưng](../reports/tree_feature_importance.csv), [độ rộng khoảng](../reports/tree_intervals.csv) và [chỉ số theo tập/trạm](../reports/tree_metrics.csv) là đầu ra có thể kiểm tra. Feature importance là mức giảm độ hỗn tạp khi chia cây; các đặc trưng trễ và trung bình có tương quan nên không được diễn giải như tác động nhân quả.
- Hàm `what_if_at` cho RF đa nhiệm và `what_if_blend_at` cho phương án kết hợp trả đúng các cột `pollutant, base, value` cho `app/utils/data.py`. Khi đổi giá trị hiện tại một lượng Δ, ba trung bình 3/6/24 giờ của biến đó đổi Δ/3, Δ/6, Δ/24; các giá trị trễ giữ nguyên. Với `rf_blend`, nhánh Persistence của PM2.5 cũng đổi theo số hiện tại. Trang app vẫn cần thành viên 3 kết nối hàm tương ứng với nguồn dự báo thật.

**Kết quả Test của mô hình cây:** [bảng chi tiết MAE/RMSE/R² và số mẫu theo trạm](../reports/tree_metrics.csv) dùng cùng 3.609 mẫu Test cho mọi model. RF đa nhiệm thuần giảm MAE so với Persistence ở 4/9 cặp mốc–chất; RF kết hợp giảm MAE ở 9/9 cặp khi gộp trạm, nhưng chỉ 48/54 cặp nếu xét riêng từng trạm (trạm 1: 6/9 với 93 mẫu). RF đa nhiệm thuần không thắng RF đơn nhiệm ở phần lớn cặp, vì vậy không được dùng chỉ số của `rf_blend` để tuyên bố lợi thế học đa nhiệm. Test đã được xem trong quá trình phát triển trước khi đổi mốc Train nên các chỉ số sau đây là **kết quả thực nghiệm**, chưa phải phép đánh giá mù độc lập; muốn kết luận tổng quát hóa mạnh hơn cần thêm dữ liệu tương lai chưa dùng để thiết kế.

| Mốc | Chất | Persistence MAE | RF chung MAE | RF riêng MAE | RF kết hợp MAE | RF kết hợp RMSE | RF kết hợp R² |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 giờ | PM2.5 | 3,08 | 3,69 | 3,08 | 3,05 | 6,66 | 0,486 |
| 1 giờ | NO₂ | 9,94 | 10,31 | 8,98 | 8,84 | 13,21 | 0,858 |
| 1 giờ | O₃ | 11,45 | 11,18 | 10,34 | 10,12 | 15,44 | 0,746 |
| 6 giờ | PM2.5 | 6,88 | 7,11 | 6,00 | 6,14 | 9,74 | −0,140 |
| 6 giờ | NO₂ | 32,05 | 15,08 | 14,22 | 13,47 | 18,74 | 0,710 |
| 6 giờ | O₃ | 28,89 | 18,80 | 18,49 | 16,23 | 22,85 | 0,429 |
| 24 giờ | PM2.5 | 6,21 | 7,82 | 7,86 | 6,00 | 9,88 | −0,271 |
| 24 giờ | NO₂ | 14,56 | 13,85 | 14,22 | 13,62 | 19,46 | 0,688 |
| 24 giờ | O₃ | 17,72 | 17,87 | 17,79 | 16,38 | 23,24 | 0,437 |

MAE và RMSE có đơn vị µg/m³; R² không có đơn vị. Số làm tròn từ file CSV, chạy với scikit-learn 1.10.0 (phiên bản lưu trong manifest). Baseline số cùng giờ ngày gần nhất còn thấp hơn RF chung ở cả ba chất tại mốc 6 giờ. R² của `rf_blend` ở PM2.5 sau 6 và 24 giờ vẫn âm dù MAE thấp hơn Persistence, nên cần trình bày cả ba chỉ số. [Khoảng lấy mẫu lại theo ngày](../reports/tree_blend_uncertainty.csv) cho mức giảm MAE của PM2.5 sau 24 giờ là 0,204 µg/m³, với cận dưới 95% thực nghiệm chỉ 0,002; kết quả này rất mong manh và phép lấy mẫu lại không sửa được việc Test đã được xem. Độ phủ Test của khoảng 80% là 82,1–92,2% với `rf_blend` và 77,2–89,3% với RF chung; mức phủ cao hơn 80% có thể đồng nghĩa khoảng quá rộng. Tại 1 giờ, phép giữ số hiện tại rất mạnh do chuỗi thay đổi chậm; RF có xu hướng làm phẳng dao động. Phân bố các tập khác nhau có thể làm mô hình suy giảm ở mốc 24 giờ; đây là giả thuyết cần kiểm tra thêm, không phải kết luận đã chứng minh.

**Cần bổ sung cho Linear Regression, Ridge, Lasso và SVR:** tham số đã thử và chọn, thời gian huấn luyện và kết quả đánh giá.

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
| 2 · Mô hình cây và học đa nhiệm | `src/airguard/models/trees.py`, `src/airguard/models/train_trees.py`, đầu ra `models/` và `reports/tree_*.csv` | Phần cây và Random Forest ở 2.3 |
| 3 · Hồi quy, đánh giá và dashboard | `src/airguard/models/linear.py`, `src/airguard/evaluation/`, `reports/`, `app/` | Phần Ridge, Lasso, SVR ở 2.3, mục 2.4, ảnh ở docs/01 |
