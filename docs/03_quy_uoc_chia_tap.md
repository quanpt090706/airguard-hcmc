# Quy ước chia tập dữ liệu cho cả nhóm

**Dùng cùng 10.802 mẫu cho tất cả mô hình.** Mỗi dòng là một cặp `(station, issued_at)` và có 9 nhãn, gồm PM2.5, NO₂, O₃ sau 1, 6 và 24 giờ. Đọc cột `split` để chọn tập. Không chia lại, xáo trộn giữa các tập hay lọc riêng từng mô hình. Các thành viên cần tạo lại dữ liệu trung gian sau khi cập nhật mốc chia.

## Mốc thời gian dùng chung

Giờ TP.HCM (UTC+7), tính cả ngày đầu và ngày cuối trong bảng; trong mã, biên cuối là loại trừ. Giờ phát và cả ba giờ đích phải cùng tập. Ví dụ, dự báo phát lúc 08h ngày 06/05 có nhãn 24 giờ rơi vào Validation nên bị loại khỏi Train. Lịch sử trước đầu tập vẫn dùng được nếu đã biết lúc phát.

[Forecasting: Principles and Practice, mục 5.8](https://otexts.com/fpp3/toolbox.html#evaluating-point-forecast-accuracy) khuyến nghị đánh giá trên giai đoạn đến sau dữ liệu huấn luyện; [tài liệu `TimeSeriesSplit` của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) cũng tránh học từ tương lai và lưu ý điều kiện mẫu cách đều. Dữ liệu này có nhiều trạm và giờ thiếu, nên mã chia bằng **mốc giờ lịch chung** và loại mẫu nếu nhãn +24 giờ chạm biên, thay vì chia theo thứ tự hàng hoặc `gap` tính bằng số hàng.

| Tập | Thời gian năm 2021 | Mẫu đã lọc | Tỷ lệ | Mục đích |
| --- | --- | ---: | ---: | --- |
| `train` | 23/02 – 06/05 | 4.517 | 41,82% | Học ngưỡng làm sạch, chuẩn hóa và huấn luyện |
| `validation` | 07/05 – 31/05 | 2.676 | 24,77% | Chọn cấu hình và hiệu chỉnh khoảng dự báo cho RF |
| `test` | 01/06 – 27/07 | 3.609 | 33,41% | Đánh giá sau khi khóa cấu hình |

| Tập / Trạm | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 741 | 584 | 631 | 952 | 877 | 732 |
| Validation | 506 | 444 | 463 | 522 | 320 | 421 |
| Test | 93 | 739 | 667 | 829 | 530 | 751 |

## Vì sao chọn các mốc này?

[Khảo sát độ phủ](../reports/sample_coverage.csv) cho thấy tháng 5 có dữ liệu ở cả 6 trạm. Giữ Test 01/06–27/07 để đánh giá đủ 6 trạm: trạm 1 có 93 mẫu sau lọc; chuyển Test sang tháng 7 chỉ còn 22 mẫu ở trạm này. Trạm 5 không còn nhãn đủ ba chất sau 27/07. Dùng năm 2022 cho Test thì trạm 1 và 5 không đủ nhãn.

Mốc đầu Validation được dịch từ 01/05 sang 07/05 để thêm 864 mẫu Train, vẫn giữ nguyên tập Test và đủ dữ liệu Validation cho hai công việc tách biệt của TV2: **1.151 mẫu** trước 16/05 để chọn cấu hình/trọng số, **1.384 mẫu** từ 16/05 để hiệu chỉnh khoảng. **141 mẫu** sát biên bị bỏ khỏi hai công việc vì nhãn 24 giờ có thể đi qua ranh giới. Mỗi phần đều có cả 6 trạm; ít nhất 191 mẫu/trạm ở phần chọn và 108 mẫu/trạm ở phần hiệu chỉnh. Đây là phương án dung hòa dựa trên độ phủ, **không phải tỷ lệ hay mốc cắt được chứng minh tối ưu**. Tỷ lệ 41,82 : 24,77 : 33,41 chỉ là kết quả sau lọc.

Để kiểm tra tính so sánh được, pipeline mốc cũ đã được chạy lại trong thư mục tạm từ cùng CSV và cache thời tiết. So Test cũ với Test mới cho **3.609 khóa giống hệt, 0 khóa thêm hoặc mất; cả 63 đặc trưng X và 9 nhãn Y trên từng khóa cũng giống hệt**. Mốc Train/Validation, bộ chuẩn hóa và các model học lại thay đổi.

**Phạm vi dữ liệu:** 4.517 mẫu Train (41,82%) là số mẫu *sau lọc*, không phải phần dữ liệu được tải. CSV HealthyAir trên máy có 52.548 dòng từ 6 trạm đến 21/06/2022; cache ERA5 bao phủ mọi giờ theo từng trạm và không thiếu bốn biến thời tiết. Nhiều dòng ngoài tập học vì nằm ngoài thời kỳ chung hoặc thiếu số đo/đặc trưng/nhãn. Không điền số đo giả để tăng số lượng. Xem [số dòng bị loại theo từng điều kiện](../reports/split_counts.csv) và luôn báo số mẫu cùng sai số từng trạm, nhất là trạm 1 chỉ có 93 mẫu Test.

Kiểm kê các mốc khác bằng `select_samples` sau khi tạo `features.parquet` và `baselines.parquet`: chạy `python -m airguard.features.audit_splits` để tái tạo [bảng sàng lọc theo trạm](../reports/split_options.csv). Với mốc khác mốc chính thức, đây chỉ là **số đếm tham khảo** vì ngưỡng làm sạch cảm biến được học trên Train và phải chạy lại toàn bộ pipeline mới có số chính thức. Việc chọn mốc không dùng MAE trên Test.

| Bắt đầu Validation / Test | Train | Validation | Test | Ít nhất mỗi trạm ở Validation | Test trạm 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 07/05 / 01/06 · đang dùng | 4.517 | 2.676 | 3.609 | 320 | 93 |
| 01/05 / 01/06 · trước đây | 3.653 | 3.540 | 3.609 | 464 | 93 |
| 10/05 / 01/06 · sàng lọc | 4.949 | 2.244 | 3.609 | 248 | 93 |
| 10/05 / 05/06 · sàng lọc | 4.949 | 2.605 | 3.232 | 248 | 93 |
| 01/06 / 01/07 · sàng lọc | 7.337 | 2.185 | 1.333 | 71 | 22 |

Không có tỷ lệ Train/Validation/Test tối ưu chung cho mọi chuỗi thời gian. Đẩy Train đến 10/05 cho nhiều mẫu học hơn nhưng chỉ còn 719 mẫu trước 16/05 để chọn model/trọng số; trạm 5 còn 119 mẫu ở phần này. Mốc 07/05 giữ 1.151 mẫu và 191 mẫu trạm 5 ở phần chọn, 1.384 mẫu và 108 mẫu trạm 5 ở phần hiệu chỉnh. Các ngưỡng số mẫu là tiêu chí thực hành để tránh phần Validation quá mỏng, không phải bảo đảm thống kê. Toàn bộ nhóm phải dùng cùng mốc và tạo lại dữ liệu, model, chỉ số. Test không được dùng để fit hay chọn tham số, nhưng Test cũ đã được xem trong quá trình phát triển nên kết quả sau đổi mốc vẫn là **đánh giá thực nghiệm**, chưa phải đánh giá mù độc lập. Muốn kết luận mạnh hơn cần dữ liệu tương lai chưa dùng để thiết kế.

### Đoạn mô tả dùng trong báo cáo

"Dữ liệu quan trắc theo giờ của sáu trạm được chia theo thứ tự thời gian TP.HCM: Train từ 23/02 đến 06/05/2021 (4.517 mẫu), Validation từ 07/05 đến 31/05/2021 (2.676 mẫu), và Test từ 01/06 đến 27/07/2021 (3.609 mẫu). Mỗi mẫu cần đủ đầu vào tại giờ phát và nhãn cho ba chất ở các mốc +1, +6, +24 giờ; mẫu có nhãn +24 giờ chạm biên tập bị loại. Ngưỡng làm sạch và bộ chuẩn hóa chỉ học từ Train. TV2 chọn cấu hình và trọng số trên 1.151 mẫu đầu Validation, bỏ 141 mẫu sát biên nội bộ, và hiệu chỉnh khoảng trên 1.384 mẫu cuối. Mốc chia được chọn theo độ phủ trạm và số mẫu cho từng bước, không tối ưu theo điểm Test. Test của mốc cũ đã được xem nên các kết quả Test hiện tại được trình bày là thực nghiệm; cần dữ liệu tương lai mới để đánh giá mù độc lập."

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

Sau khi đối chiếu số mẫu, chạy `python -m airguard.models.train_trees`. Lệnh chọn tham số trên Validation rồi xuất kết quả Test. Test đã được xem trong quá trình phát triển, vì vậy các chỉ số hiện tại là kết quả thực nghiệm, chưa phải đánh giá mù độc lập. Các file model và dự báo chi tiết nằm trong thư mục Git bỏ qua; bảng tham số, feature importance và chỉ số theo trạm nằm ở `reports/tree_*.csv`. Xem [phương pháp và giới hạn của mô hình cây](02_kien_truc_va_du_lieu.md#cây-quyết-định-và-random-forest--thành-viên-2).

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
    "train": 4517, "validation": 2676, "test": 3609,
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
assert len(checked) == 2676 * 9 and checked["y_pred"].notna().all()
```

Lặp lại theo từng mô hình. Nếu thiếu dự báo, đối chiếu các khóa bị thiếu trước khi tính điểm. Cột `baseline` trên dashboard lấy từ Persistence.

## Dự báo đối chiếu của Quân

Sau khi chạy lại các bước trên theo mốc Validation **07/05/2021**, huấn luyện lại Linear Regression trên 4.517 mẫu Train và xuất dự báo cho toàn bộ Validation. Hai phần Validation ở mục mô hình cây chỉ phục vụ việc chọn cấu hình và hiệu chỉnh khoảng của TV2. Giữ đủ 2.676 mẫu khi bàn giao.

```bash
python -m airguard.models.linear_baseline
```

Lệnh ghi `models/linear.json`, [bảng kiểm tra Validation](../reports/linear_validation.csv) và `data/processed/quan_validation.parquet`. Khi đã khóa cấu hình, dùng lệnh sau để xuất Test từ đúng mô hình đã lưu. Lệnh này không huấn luyện lại và không chấm điểm Test.

```bash
python -m airguard.models.linear_baseline --test
```

| File trong `data/processed/` | Mẫu | Dòng mỗi mô hình | Tổng dòng |
| --- | ---: | ---: | ---: |
| `quan_validation.parquet` | 2.676 | 24.084 | 72.252 |
| `quan_test.parquet` | 3.609 | 32.481 | 97.443 |

Lệnh `--test` còn tạo `linear_predictions.parquet` cho bộ đánh giá chung. File chỉ chứa `linear`, có cột `split`, gồm 24.084 dòng Validation và 32.481 dòng Test. Chặn dự báo âm tại 0 trong file chung theo quy tắc của Ridge, Lasso và SVR. Hai file `quan_*` ở trên dùng đối chiếu dự báo gốc. Hai baseline đã có trong file của Long.

Long xem [năm bộ cột cho Ablation Study](05_ablation.md) để nạp cùng mẫu và nhãn.

```python
import pandas as pd
from airguard.models.baselines import FORECAST_KEYS

quan = pd.read_parquet("data/processed/quan_validation.parquet")
assert not quan.duplicated(FORECAST_KEYS + ["model"]).any()
assert quan.groupby("model").size().to_dict() == {
    "linear": 24084, "persistence": 24084, "same_hour": 24084,
}
assert quan.groupby(FORECAST_KEYS)["y_true"].nunique().eq(1).all()
```

## Đánh giá thời gian mở rộng

Hoàng Anh dùng kỳ **01/04–21/06/2022** để kiểm tra các mô hình đã khóa sau gần một năm. Kỳ này lấy theo [độ phủ đã khảo sát](../reports/sample_coverage.csv) ở dòng `late_test / test`. Trạm 1 và 5 có số đo đến tháng 6/2022 nhưng ngày cuối đủ ba chất lần lượt là 09/10/2021 và 27/07/2021. Vì vậy, so sánh riêng hai giai đoạn trên cùng bốn trạm.

| Kỳ | Trạm 2 | Trạm 3 | Trạm 4 | Trạm 6 | Tổng mẫu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test 01/06–27/07/2021 | 739 | 667 | 829 | 751 | 2.986 |
| Mở rộng 01/04–21/06/2022 | 1.362 | 857 | 1.133 | 1.359 | 4.711 |

Sau bước xuất Test của Quân, chạy từ thư mục gốc với cùng dữ liệu đã xử lý và `models/linear.json`.

```bash
python -m airguard.features.temporal
```

- `data/processed/temporal_test.parquet` có cùng cột với `samples.parquet`, mang nhãn `split = temporal_test`. Dùng 63 đặc trưng theo thứ tự cũ và bộ chuẩn hóa trong `metadata.json` nếu mô hình cần. Lịch sử được phép bắt đầu trước 01/04. Giờ đích +24h phải trước 00h ngày 22/06 theo giờ TP.HCM. Xem [số giờ bị loại theo từng điều kiện](../reports/temporal_counts.csv).
- `data/processed/quan_temporal_test.parquet` có 127.197 dòng, gồm 42.399 dòng cho mỗi mô hình đối chiếu. Khóa, đơn vị và cách kiểm tra nhãn giống phần trên. Đọc `quan_test.parquet` và lọc `station.isin([2, 3, 4, 6])` cho kỳ 2021, được 26.874 dòng mỗi mô hình.

Các mô hình khác cần dự báo trên đúng các khóa mở rộng bằng mô hình đã lưu. Giữ nguyên ngưỡng, hệ số, trọng số kết hợp và khoảng đã hiệu chỉnh. Báo cáo MAE, RMSE, R² và số mẫu riêng theo kỳ, chất, mốc và trạm, kèm dòng gộp bốn trạm của mỗi kỳ. Giữ bảng Test sáu trạm ban đầu. Mùa và tỷ trọng mẫu từng trạm khác nhau giữa hai kỳ nên cần xem cả kết quả từng trạm khi giải thích chênh lệch.

Xem thêm [phân công thành viên](../README.md) và [kiến trúc, dữ liệu trao đổi giữa các bước](02_kien_truc_va_du_lieu.md).
