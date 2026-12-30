# Quy ước chia tập dữ liệu cho cả nhóm

**Dùng cùng 10.802 mẫu cho tất cả mô hình.** Mỗi dòng là một cặp `(station, issued_at)` và có 9 nhãn, gồm PM2.5, NO₂, O₃ sau 1, 6 và 24 giờ. Đọc cột `split` để chọn tập. Không chia lại, xáo trộn giữa các tập hay lọc riêng từng mô hình.

## Mốc thời gian dùng chung

Giờ TP.HCM (UTC+7), tính cả ngày đầu và ngày cuối. Giờ phát và cả ba giờ đích phải cùng tập. Ví dụ, dự báo phát lúc 08h ngày 30/04 có nhãn 24 giờ rơi vào tháng 5 nên bị loại. Lịch sử trước đầu tập vẫn dùng được nếu đã biết lúc phát.

| Tập | Thời gian năm 2021 | Mẫu đã lọc | Tỷ lệ | Mục đích |
| --- | --- | ---: | ---: | --- |
| `train` | 23/02 – 30/04 | 3.653 | 33,82% | Học tham số chuẩn hóa và huấn luyện |
| `validation` | 01/05 – 31/05 | 3.540 | 32,77% | Chọn cấu hình và hiệu chỉnh khoảng dự báo cho RF |
| `test` | 01/06 – 27/07 | 3.609 | 33,41% | Đánh giá sau khi khóa cấu hình |

| Tập / Trạm | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 597 | 440 | 487 | 808 | 733 | 588 |
| Validation | 650 | 588 | 607 | 666 | 464 | 565 |
| Test | 93 | 739 | 667 | 829 | 530 | 751 |

## Vì sao chọn các mốc này?

[Khảo sát ban đầu](../reports/sample_coverage.csv) cho thấy tháng 5 có đủ dữ liệu để chọn cấu hình ở cả 6 trạm. Đưa tháng 6 vào Test giúp trạm 1 có 204 mẫu sơ bộ thay vì 66 nếu chỉ dùng 01–27/07. Ngày 27/07 là ngày cuối trạm 5 có đủ ba chất. Nếu dùng Test năm 2022 thì mất cả trạm 1 và 5.

Sau khi kiểm tra lịch sử 24 giờ, trạm 1 còn 93 mẫu Test. Khi báo cáo theo trạm, ghi kèm số mẫu để người đọc thấy chênh lệch độ phủ. Xem [số dòng bị loại theo từng điều kiện](../reports/split_counts.csv). Các mốc này ưu tiên đánh giá đủ sáu trạm, giới hạn kết luận trong giai đoạn khảo sát.

**Đánh đổi giữa Train và độ phủ Test:** 3.653 mẫu Train (33,82%) là số mẫu *sau lọc*, không phải chỉ tải 33,82% dữ liệu gốc. CSV HealthyAir trên máy có 52.548 dòng từ 6 trạm đến 21/06/2022; cache ERA5 bao phủ mọi giờ theo từng trạm và không thiếu bốn biến thời tiết. Phần lớn dòng ngoài tập học bị loại do mốc thời gian dùng chung hoặc thiếu số đo/đặc trưng/nhãn; không điền số đo giả để tăng số lượng. Tập Train ngắn là giới hạn của thiết kế giữ đủ sáu trạm và cùng khóa cho mọi model, cần nói rõ khi thuyết trình.

Kiểm kê các mốc khác bằng đúng điều kiện lọc của `select_samples` (chỉ thay hai biên Train/Validation để phân tích, **không đổi tập chính thức**):

| Kết thúc Train / Validation | Train | Validation | Test | Test trạm 1 |
| --- | ---: | ---: | ---: | ---: |
| 01/05 / 01/06 · đang dùng | 3.653 | 3.540 | 3.609 | 93 |
| 10/05 / 10/06 | 4.949 | 2.954 | 2.872 | 71 |
| 15/05 / 15/06 | 5.669 | 2.693 | 2.519 | 50 |
| 01/06 / 01/07 | 7.337 | 2.185 | 1.333 | 22 |

Không có tỷ lệ Train/Validation/Test tối ưu chung cho mọi chuỗi thời gian. Tăng Train bằng cách đẩy biên về sau làm phần kiểm thử của trạm 1 rất mỏng; dùng năm 2022 cho Test thì trạm 1 và 5 không còn đủ nhãn. Phương án đổi mốc cần cả nhóm chốt lại và chạy lại **mọi** mô hình trên cùng khóa, không chỉ riêng TV2. Với quy ước hiện tại, mô hình cây dùng 2.015 mẫu đầu Validation để chọn tham số/trọng số, bỏ 141 mẫu sát biên 16/05 để nhãn 24 giờ không tràn sang phần sau, và dùng 1.384 mẫu cuối để hiệu chỉnh khoảng. Test không dùng để fit, chọn tham số hay trọng số.

## Tái tạo và kiểm tra dữ liệu

Git bỏ qua `data/processed/`. Từ thư mục gốc với môi trường Python 3.12 đã kích hoạt, chạy các lệnh dưới đây. Nếu đã có bộ dữ liệu Open-Meteo lưu cục bộ, bỏ `--download` để dùng lại.

Trên PowerShell có bảng mã không hỗ trợ tiếng Việt, đặt `$env:PYTHONIOENCODING = "utf-8"` trước khi chạy để các lệnh in kết quả không lỗi mã hóa.

```bash
uv pip install -e ".[app,dev,ml]"
python -m airguard.data.prepare --download
python -m airguard.data.quality
python -m airguard.features.build
python -m airguard.models.baselines
python -m airguard.features.split
```

Đối chiếu số mẫu theo trạm với bảng trên. Nếu lệch, kiểm tra phiên bản mã, dữ liệu thời tiết và `reports/split_counts.csv` trước khi so sánh. Dùng hai file sau cùng nhau trong `data/processed/`.

- `samples.parquet` chứa khóa, cột `split`, X và Y ở đơn vị gốc. Mỗi dòng đủ đầu vào, 9 nhãn và 9 dự báo của từng baseline.
- `metadata.json` chứa mốc chia, thứ tự cột, số mẫu, tham số chuẩn hóa X và ba bộ tham số chuẩn hóa Y theo từng mốc. Mọi tham số chỉ học từ Train.

## Huấn luyện mô hình cây

Sau khi đối chiếu số mẫu, chạy `python -m airguard.models.train_trees`. Lệnh chọn tham số trên Validation và xuất kết quả Test một lần sau khi đã khóa cấu hình. Các file model và dự báo chi tiết nằm trong thư mục Git bỏ qua; bảng tham số, feature importance và chỉ số theo trạm nằm ở `reports/tree_*.csv`. Xem [phương pháp và giới hạn của mô hình cây](02_kien_truc_va_du_lieu.md#cây-quyết-định-và-random-forest--thành-viên-2).

## Thứ tự đặc trưng dùng chung

**Long và Hoàng Anh dùng cùng danh sách `FEATURE_COLUMNS`** trong [features/build.py](../src/airguard/features/build.py) cho tất cả mô hình. Mỗi dòng có 63 cột X theo thứ tự dưới đây. Trong mỗi nhóm 7 biến, thứ tự là `pm25, no2, o3, temperature, humidity, wind_speed, rain`.

| Vị trí | Nội dung | Ví dụ |
| --- | --- | --- |
| 1–7 | Giá trị hiện tại | `pm25` |
| 8–35 | Trễ 1, 3, 6, 12 giờ, mỗi độ trễ gồm 7 biến | `pm25_lag_1h` |
| 36–56 | Trung bình 3, 6, 24 giờ, mỗi cửa sổ gồm 7 biến và tính cả giờ phát | `pm25_mean_3h` |
| 57 | Giờ địa phương từ 0 đến 23 | `hour` |
| 58–63 | Sáu cột chỉ báo trạm, chỉ một cột bằng 1 | `station_1` đến `station_6` |

## Lấy X và Y

Ví dụ dưới đây lấy dữ liệu Train cho mốc 6 giờ. Chuyển sang `validation` hoặc `test` bằng cách thay giá trị lọc ở cột `split`. Giữ nguyên các bộ chuẩn hóa đã nạp.

```python
from airguard.features.build import FEATURE_COLUMNS, target_columns
from airguard.features.split import load_dataset

samples, scaler_x, scaler_y = load_dataset()
assert samples.groupby("split").size().to_dict() == {
    "train": 3653, "validation": 3540, "test": 3609,
}
h = 6
train = samples.loc[samples["split"] == "train"]
keys = train[["station", "issued_at"]]
X = train[FEATURE_COLUMNS]
Y = train[target_columns((h,))]
X_scaled = scaler_x.transform(X)
Y_scaled = scaler_y[h].transform(Y)
```

- **Long** dùng cùng X cho RF chung và RF riêng. Mô hình chung dùng ba cột `Y_scaled` theo thứ tự PM2.5, NO₂, O₃. Mô hình riêng lấy từng cột, giữ nguyên thứ tự dòng. Với Thử tay, khi tăng một biến hiện tại một lượng Δ, tăng ba trung bình trượt của biến đó lần lượt Δ/3, Δ/6, Δ/24. Giữ nguyên các độ trễ.
- **Hoàng Anh** dùng `X_scaled` cho hồi quy và SVR. Với SVR lấy một cột nhãn mỗi lần. Nếu mô hình dự báo trên thang chuẩn hóa, ghép đủ ba cột đúng thứ tự rồi dùng `scaler_y[h].inverse_transform(dự_báo)` để đổi về µg/m³ trước khi tính sai số.

## Ghép với nhãn thật

`truth_table` trả một dòng cho mỗi trạm, giờ phát, mốc và chất. Ví dụ kiểm tra các dự báo Persistence trên Validation. Bảng baseline có cả giờ ngoài tập chung nên bắt đầu phép ghép từ bảng nhãn đã lọc.

```python
import pandas as pd
from airguard.features.split import truth_table
from airguard.models.baselines import FORECAST_KEYS

truth = truth_table(samples.loc[samples["split"] == "validation"])
baseline = pd.read_parquet("data/processed/baselines.parquet")
pred = baseline.loc[baseline["model"] == "persistence"]
checked = truth.merge(pred, on=FORECAST_KEYS, how="left", validate="one_to_one")
assert len(checked) == 3540 * 9 and checked["y_pred"].notna().all()
```

Lặp lại theo từng mô hình. Nếu thiếu dự báo, đối chiếu các khóa bị thiếu trước khi tính điểm. Cột `baseline` trên dashboard lấy từ Persistence.

Xem thêm [phân công thành viên](../README.md) và [kiến trúc, dữ liệu trao đổi giữa các bước](02_kien_truc_va_du_lieu.md).
