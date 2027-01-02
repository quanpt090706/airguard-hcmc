# 4. Giải thích code: hồi quy, đánh giá và dashboard

Tài liệu cho người đọc, review và trình bày phần của thành viên 3. Đọc theo thứ tự file trong mục 4.1 là theo đúng đường đi của dữ liệu.

## 4.1 Luồng chạy

```text
samples.parquet (mẫu chung, đã chia Train / Validation / Test)
   │
   ├─ train_regression.py ── gọi linear.py ──► regression_predictions.parquet
   ├─ train_trees.py (TV2) ──────────────────► tree_predictions.parquet
   └─ Linear Regression (TV1)          ──────► linear_predictions.parquet
                                                   │
evaluation/run.py  ◄───────────────────────────────┘
   1. combine.py    ghép, kiểm tra mọi model cùng mẫu
   2. intervals.py  thêm khoảng 80%
   3. metrics.py    tính MAE, RMSE, R²
   │
   ▼
reports/predictions.parquet, metrics.csv
   │
app/utils/data.py ──► bốn trang trong app/app_pages/
   ▲
app/journey/journey.html (bài trình bày trang Thử tay, build.py dựng sẵn từ journey.py)
```

## 4.2 Cách tổ chức code

| Nguyên tắc | Thể hiện trong code |
| --- | --- |
| Tách tầng | `src/airguard/` tính toán, `app/utils/data.py` lấy dữ liệu, `app/app_pages/` hiển thị. Trang không tự đọc file hay gọi model. |
| Mỗi file một việc | `combine` ghép, `intervals` tính khoảng, `metrics` chấm điểm, `run` chỉ gọi lần lượt. |
| Cùng loại thì viết giống nhau | `fit_ridge`, `fit_lasso`, `fit_svr` cùng tham số và cùng kiểu trả về. Sáu chặng có sáu hàm vẽ `show_*`. |
| Không lặp code | Ba hàm fit dùng chung `choose_best`. |
| Sai thì dừng sớm | Số mẫu lệch, khóa trùng hoặc số thật không khớp đều báo lỗi trước khi lưu. |

## 4.3 Việc của từng hàm

**`models/linear.py`**

| Hàm | Việc |
| --- | --- |
| `choose_best` | Fit từng cấu hình trên Train, đo MAE trên phần đầu Validation, giữ cấu hình thấp nhất. |
| `fit_ridge`, `fit_lasso`, `fit_svr` | Gọi `choose_best` với đúng loại model. |
| `predict_concentration` | Dự báo, đổi về µg/m³, chặn số âm về 0. |

**`models/train_regression.py`**

| Hàm | Việc |
| --- | --- |
| `run` | Đọc mẫu, chuẩn hóa X, lặp ba mốc, kiểm tra rồi lưu. |
| `split_samples` | Lấy Train, 1.151 mẫu chọn tham số, và phần cần dự báo. |
| `fit_horizon` | Fit cả ba loại model ở một mốc. |
| `check_predictions` | Đủ dòng, không trùng, không có giá trị trống. |

**`evaluation/`**

| Hàm | Việc |
| --- | --- |
| `load_predictions` | Đọc đủ file dự báo của ba thành viên; thiếu file thì báo lỗi. |
| `check_same_keys` | Kiểm tra đủ 10 tên model, đúng cùng mẫu và cùng số thật. |
| `fit_interval_width` | Sắp sai số Validation tăng dần, lấy số ở vị trí `ceil((n+1) × 0,8)`. |
| `add_intervals` | Cận dưới và trên bằng dự báo trừ, cộng độ rộng đó. |
| `build_metrics_table` | Tính chỉ số theo trạm, model, mốc, chất. Trạm 0 là gộp cả sáu trạm. |

**`journey.py`**: mỗi hàm là một chặng của trang Thử tay.

| Chặng | Hàm | Việc |
| --- | --- | --- |
| 1 | `raw_day` | 24 giờ số đo gốc. |
| 2 | `cleaned_day` | 24 giờ sau khi thay số nghi lỗi và ô thiếu. |
| 3 | `feature_rows` | Dòng 63 đặc trưng gốc và dòng sau khi đổi điều kiện. |
| 4 | `scaled_rows` | Chuẩn hóa hai dòng đó. |
| 5 | `model_guesses` | Dự báo của mọi model, gồm Linear Regression, cho cả hai dòng. |
| 6 | `final_result` | Trộn Random Forest với baseline, thêm khoảng 80%. |

## 4.4 Câu hỏi thường gặp

**Vì sao chia theo thời gian, không xáo trộn?** Hai giờ liền nhau gần giống nhau. Xáo trộn sẽ để model thấy giờ ngay cạnh giờ cần đoán, sai số thấp giả tạo.

**Vì sao chia Validation làm hai phần?** Phần đầu để chọn tham số, phần cuối để tính khoảng 80%. Dùng chung một phần thì sai số đã được chọn cho đẹp, khoảng sẽ hẹp hơn thực tế.

**Vì sao Ridge, Lasso, SVR cần chuẩn hóa còn cây thì không?** Ba model đầu phạt hệ số lớn hoặc đo khoảng cách, nên biến có đơn vị lớn sẽ lấn át. Cây chỉ hỏi một biến lớn hơn hay nhỏ hơn một ngưỡng.

**Vì sao SVR có ba model mỗi mốc?** SVR của scikit-learn chỉ dự báo một số mỗi lần. Ridge và Lasso dự báo được ba số cùng lúc.

**Model cuối cùng là gì?** RF kết hợp: một phần Random Forest cộng một phần baseline. Tỷ lệ chọn trên Validation riêng cho từng mốc và chất, ví dụ PM2.5 mốc 1 giờ là 10% Random Forest và 90% giữ số hiện tại.

**Vậy PM2.5 gần như chỉ giữ số hiện tại?** Ở mốc 1 giờ thì đúng. PM2.5 thay đổi chậm nên cách này rất mạnh, và RF kết hợp chỉ giảm MAE từ 3,08 xuống 3,05. Lợi ích rõ hơn ở NO₂ và O₃ mốc 6 giờ: 32,05 xuống 13,47 và 28,89 xuống 16,23.

**SVR tốt hơn ở PM2.5 mốc 6 và 24 giờ, sao không dùng?** Ta chỉ biết điều đó sau khi xem Test. Chọn lại model theo Test thì điểm Test không còn công bằng.

**Học chung có tốt hơn học riêng không?** Phần lớn là không: RMSE thấp hơn ở 2/9 trường hợp, đều ở mốc 24 giờ. Bảng ở [mục 2.4](02_kien_truc_va_du_lieu.md#24-đánh-giá).

**R² âm nghĩa là gì?** Đoán kém hơn việc luôn trả lời bằng trung bình của Test. PM2.5 mốc 6 và 24 giờ gặp tình trạng này ở nhiều model, nên không nên tin dự báo PM2.5 xa như dự báo 1 giờ.

**Kéo gió lên sao PM2.5 gần như không đổi?** Phần giữ số hiện tại không phụ thuộc gió, chỉ phần Random Forest đổi. Trang này cho thấy phản ứng của model, không chứng minh gió gây ra hay làm giảm ô nhiễm.

**Hạn chế cần nói trước?** Test đã được xem trong lúc phát triển nên chưa phải đánh giá độc lập. Dữ liệu Test chỉ gồm tháng 6 và 7/2021. Trạm 1 chỉ có 93 mẫu Test.
