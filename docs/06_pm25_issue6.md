# Chốt phần TV2: cải thiện PM2.5 ở +6h và +24h (Issue #6)

Phần Decision Tree, RF đa nhiệm/đơn nhiệm, tuning, feature importance, khoảng dự báo và what-if của TV2 đã có trong `train_trees.py`/`trees.py` và đã merge trước Issue #6. Tài liệu này ghi quyết định cuối cho phần cải thiện PM2.5. Đây là kết quả trên dữ liệu lịch sử, không phải kiểm tra mù độc lập: Test 2021 đã được xem trong quá trình phát triển dự án.

## Quy tắc chọn và mô hình giao

- Giữ nguyên 4.517 Train, 2.676 Validation và 3.609 Test của sáu trạm. Chỉ dùng 1.151 mẫu đầu Validation để chọn cấu hình; bỏ 141 mẫu sát biên +24h; dùng 1.384 mẫu cuối để hiệu chỉnh khoảng 80%.
- Trên Train, RF học `log1p(PM2.5 đích) - nền PM2.5` rồi chuẩn hóa mục tiêu. Nền và đặc trưng chỉ dùng giá trị đã biết tại giờ phát. RF chung giữ NO₂/O₃ làm đầu ra phụ để so với RF riêng, nhưng **model bàn giao chỉ trả PM2.5**.
- Với mỗi mốc, chọn RF có `MAE / MAE(rf_blend) + RMSE / RMSE(rf_blend)` nhỏ nhất trên phần đầu Validation. Cấu hình được khóa trước khi đọc Test. Kết quả: **+6h `rf_multi_residual_cycle_63`**, **+24h `rf_multi_residual`**. Cả hai dùng 96 cây, tối thiểu 50 mẫu/lá, `max_features=0.7`, seed 42.
- Đối chứng chu kỳ 28 ngày chỉ dùng số đo PM2.5 **đã làm sạch** đến giờ phát; gom giờ đích và hai giờ kề, giảm trọng số theo thời gian, lùi về nền 24 giờ khi thiếu. Nó kém RF chọn trên Validation và ở phần lớn cửa sổ phát triển, nên không được chọn lại nhờ điểm Test đẹp hơn.

MAE/RMSE tính bằng µg/m³; R² không có đơn vị. Mỗi dòng ở một tập chấm trên cùng khóa mẫu.

| Mốc | Model | Validation MAE / RMSE / R² (n=1.151) | Test MAE / RMSE / R² (n=3.609) |
| --- | --- | --- | --- |
| +6h | `rf_blend` hiện tại | 6,401 / 10,061 / 0,211 | 6,142 / 9,739 / −0,140 |
| +6h | **RF chênh lệch được chọn** | **5,701 / 9,427 / 0,307** | **5,603 / 9,059 / 0,014** |
| +6h | Đối chứng 28 ngày | 7,406 / 10,159 / 0,195 | 4,975 / 8,389 / 0,154 |
| +24h | `rf_blend` hiện tại | 8,108 / 13,078 / −0,163 | 6,004 / 9,876 / −0,271 |
| +24h | **RF chênh lệch được chọn** | **7,454 / 11,352 / 0,124** | **5,884 / 8,549 / 0,048** |
| +24h | Đối chứng 28 ngày | 8,303 / 11,645 / 0,078 | 4,803 / 7,998 / 0,167 |

## Những điểm phải giữ khi sử dụng kết quả

- Ở 5% nhãn PM2.5 cao nhất của Test (181 mẫu/mốc), MAE RF mới là **26,678 so với 23,672** của `rf_blend` tại +6h; **23,341 so với 21,153** tại +24h. Do đó chưa nên đổi model đang phục vụ dashboard chỉ vì điểm gộp tốt hơn.
- R² Test dương nhưng nhỏ. Chỉ 2/6 trạm có R² dương ở mỗi mốc; kết quả thay đổi theo cửa sổ thời gian. +24h, khoảng lấy mẫu lại theo ngày cho mức giảm MAE so với `rf_blend` cắt qua 0.
- Nền 24 giờ không RF đạt Test +24h MAE 5,167, RMSE 8,177; đối chứng 28 ngày còn tốt hơn. Đây là bằng chứng RF không phải nguyên nhân của toàn bộ cải thiện, nhưng không dùng Test để thay cấu hình đã chọn.
- Nếu thay toàn bộ RF chung, NO₂ xấu đi: MAE +6h 21,128 so với RF chung cũ 15,083; +24h 15,644 so với 13,850. Model xuất ra chỉ cung cấp PM2.5; +1h, NO₂ và O₃ của hệ thống vẫn dùng mô hình cũ.
- Khoảng 80% hiệu chỉnh trên Validation có độ phủ Test 86,7% (+6h) và 91,6% (+24h). Chúng có xu hướng rộng. Kỳ 2022 giữ cho TV3 đánh giá sau khi khóa cấu hình, không dùng để chọn lại model này.

**Quyết định TV2:** bàn giao hai model PM2.5 đã chọn cùng kết quả so sánh và giới hạn nêu trên; giữ `rf_blend` của dashboard cho đến khi nhóm quyết định sau kiểm tra độc lập, đặc biệt vì bỏ sót đỉnh cao. Không tuyên bố đạt mục tiêu R² 0,2.

## Tái lập và sử dụng

Sau khi tạo `data/processed/` và kết quả mô hình cây theo [README](../README.md), chạy từ gốc repo bằng PowerShell:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python -m airguard.models.experiment_pm25
.\.venv\Scripts\python -m pytest -q tests/test_pm25_residual.py
```

Lệnh đầu ghi các bảng CSV và `issue6_config.json` của lần chạy vào `data/processed/issue6_reports/`. Các bảng trong `reports/` là kết quả đã công bố của PR #8, dùng để đối chiếu khi [đánh giá mở rộng](07_danh_gia_2022.md). Lệnh cũng tạo `data/processed/issue6_test_predictions.parquet` và hai file `models/pm25_issue6_{6,24}h.joblib`. Git bỏ qua các file cục bộ này. Nhóm dùng scikit-learn 1.10.0 để tạo bảng công bố. Mỗi lần chạy ghi phiên bản thực tế vào `issue6_config.json`.

```python
import joblib
from airguard.models.pm25_residual import history_for_samples

history = history_for_samples(inputs, issue_time_samples)
model = joblib.load("models/pm25_issue6_6h.joblib")
pm25 = model.predict(issue_time_samples, history)
low, high = model.predict_interval(issue_time_samples, history)
```

`issue_time_samples` phải chứa các cột đặc trưng chung và số đo đã biết tại giờ phát. Model +6h dùng bộ 63 cột; model +24h dùng bộ đặc trưng gọn. `reports/issue6_selection.csv` ghi mọi phương án chọn, `issue6_test.csv` ghi Test, các file `cv`, `stations`, `high_pm`, `seeds`, `intervals`, `uncertainty` và `blends` ghi kiểm tra chi tiết. Quy trình theo [Issue #6](https://github.com/quanpt090706/airguard-hcmc/issues/6).
