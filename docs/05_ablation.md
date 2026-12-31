# Đo đóng góp của từng nhóm đặc trưng

Quân chuẩn bị các bộ cột. Long chạy RF đa đầu ra cho từng mốc 1, 6 và 24 giờ. Đây là đề xuất cho thí nghiệm, chưa có kết quả huấn luyện.

| Bộ | Cột | Phần thêm vào so với bước trước |
|---|---:|---|
| current | 3 | PM2.5, NO₂, O₃ tại giờ phát |
| lags | 15 | Ba chất trễ 1, 3, 6, 12 giờ |
| rolling | 24 | Trung bình 3, 6, 24 giờ của ba chất |
| weather | 56 | Nhiệt độ, độ ẩm, gió, mưa cùng toàn bộ độ trễ và trung bình của chúng |
| full | 63 | Giờ và sáu cột chỉ trạm |

Sau bước chia tập ở [mục 2.6](02_kien_truc_va_du_lieu.md#26-tạo-kết-quả-cho-dashboard), chạy từ gốc repo để xem danh sách cột hoặc lưu JSON.

```bash
python -m airguard.features.ablation > data/processed/ablation_columns.json
```

Ví dụ nạp cho mốc 6 giờ, dùng cùng chỉ mục cho X và Y.

```python
from pathlib import Path
import pandas as pd
from airguard.features.ablation import load_ablation
from airguard.features.build import target_columns
from airguard.features.split import load_dataset
from airguard.models.train_trees import BLEND_SELECTION_END

folder = Path("data/processed")
samples, groups = load_ablation(folder)
_, _, sy = load_dataset(folder)
train = samples.split.eq("train")
select = samples.split.eq("validation") & (
    samples.issued_at + pd.Timedelta(hours=24) < BLEND_SELECTION_END
)
assert train.sum() == 4517 and select.sum() == 1151
h = 6
y = samples[target_columns((h,))]
y_train = sy[h].transform(y.loc[train])
y_val = y.loc[select]
for name, X in groups.items():
    X_train, X_val = X.loc[train], X.loc[select]
    assert X_train.index.equals(y_train.index)
    assert X_val.index.equals(y_val.index)
    print(name, X_train.shape, X_val.shape)
```

RF dùng X gốc như thí nghiệm của Long. Nếu cần X chuẩn hóa, gọi `load_ablation(folder, scaled=True)` để dùng scaler Train. Đổi dự báo về µg/m³ bằng `sy[h].inverse_transform` trước khi so với y_val.

## Cấu hình đề xuất để Long xác nhận

Giữ `rf_multi` thuần, seed 42, 320 cây và `max_features=0.7` theo cấu hình đã chọn cho bộ đầy đủ trong `models/tree_manifest.json`. Dùng cùng tham số cho cả năm bộ ở từng mốc.

| Mốc | max_depth | min_samples_leaf |
|---|---|---:|
| 1h | None | 5 |
| 6h | 12 | 5 |
| 24h | None | 10 |

Ghi MAE, RMSE và R² từng chất, từng mốc trên 1.151 mẫu đầu Validation. Với MAE, lấy bước trước trừ bước sau, số dương là cải thiện. Tách riêng 141 mẫu giáp biên và 1.384 mẫu hiệu chỉnh. Chốt cách so sánh trước khi chạy Test. Lưu kết quả riêng để giữ nguyên model dashboard.

Chênh lệch đo đóng góp khi thêm nhóm theo thứ tự trên. Thứ tự và việc chọn tham số từ bộ đầy đủ có thể ảnh hưởng kết quả. Bước cuối đo gộp giờ và trạm.
