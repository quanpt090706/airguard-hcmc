# Quy ước chia tập dữ liệu cho cả nhóm

**Quân chuẩn bị và chia dữ liệu một lần. Long và Hoàng Anh dùng chung các tập đã chia cho tất cả mô hình.** Giữ nguyên danh sách mẫu của từng tập để khi so sánh, mọi mô hình đều dự báo cho cùng trạm, cùng giờ và cùng chất.

## Mốc thời gian dùng chung

Tất cả các trạm dùng giờ TP.HCM (UTC+7). Các khoảng dưới đây tính cả ngày đầu và ngày cuối.

| Tập | Thời gian | Mẫu sơ bộ | Dùng để làm gì? |
| --- | --- | ---: | --- |
| Train | 23/02 – 30/04/2021 | 4.790 | Học tham số chuẩn hóa và huấn luyện mô hình |
| Validation | 01/05 – 31/05/2021 | 3.793 | Chọn cấu hình mô hình và tính khoảng dự báo cho Random Forest |
| Test | 01/06 – 27/07/2021 | 4.493 | Đánh giá sau khi chốt cấu hình của tất cả mô hình |

Một mẫu ứng với một trạm tại giờ phát dự báo `t`. Nhóm dự báo PM2.5, NO₂ và O₃ sau 1, 6 và 24 giờ, tổng cộng 9 giá trị. Số mẫu trên được đếm khi đủ ba chất tại `t` và cả ba giờ đích. Số mẫu cuối cùng có thể giảm sau khi làm sạch và kiểm tra dữ liệu đầu vào.

## Vì sao chọn các mốc này?

Nhóm cần đánh giá dự báo tương lai trên cả 6 trạm. Tỷ lệ Train, Validation và Test lần lượt là 36,63%, 29,01% và 34,36% theo số mẫu sơ bộ. Tỷ lệ này phụ thuộc vào số giờ có đủ dữ liệu ở từng trạm.

- Tháng 5 có từ 464 đến 701 mẫu Validation ở mỗi trạm, giúp nhóm kiểm tra cấu hình trên cả 6 trạm.
- Bắt đầu Test từ tháng 6 giúp trạm 1 có 204 mẫu. Nếu chỉ lấy từ 01/07 đến 27/07, trạm này còn 66 mẫu.
- Ngày 27/07/2021 là ngày cuối trạm 5 có đủ ba chất. Nếu chuyển Test sang năm 2022, cả trạm 1 và trạm 5 đều thiếu nhãn để đánh giá chung.

Đổi lại, thời gian huấn luyện ngắn và kết quả chỉ phản ánh giai đoạn được đánh giá.

## Khi nhận dữ liệu

| Thành viên | Công việc |
| --- | --- |
| Quân | Bàn giao các tập đã chia, danh sách và thứ tự đặc trưng, nhãn, bộ chuẩn hóa, số mẫu từng trạm và hướng dẫn tái tạo dữ liệu. |
| Long | Dùng cùng mẫu và đặc trưng cho Decision Tree, Random Forest học chung và học riêng. Chọn cấu hình trên Validation. |
| Hoàng Anh | Dùng cùng các tập cho Ridge, Lasso và SVR. Đối chiếu trạm, giờ phát, mốc dự báo và chất trước khi tính MAE, RMSE và R² cho cả nhóm. |

**Không tự chia ngẫu nhiên hoặc lọc riêng từng mô hình.** Nếu một mô hình thiếu mẫu, báo lại khóa `(station, issued_at)` để cả nhóm kiểm tra trước khi so sánh.

Chỉ dùng thông tin đã biết đến giờ `t` để tạo đầu vào. Giờ phát và cả ba giờ đích phải thuộc cùng một tập. Ví dụ, dự báo phát lúc 08h ngày 30/04 có nhãn 24 giờ vào 08h ngày 01/05. Quân sẽ loại mẫu này khi chia tập để Train không dùng nhãn của Validation.

**Tình trạng bàn giao** — Đã kiểm kê dữ liệu và ghép thời tiết. Các tập huấn luyện, xác thực và kiểm thử đang được chuẩn bị. Thư mục `data/processed/` được Git bỏ qua nên khi bàn giao, Quân sẽ kèm lệnh tái tạo và số mẫu để cả nhóm đối chiếu.

Xem thêm [phân công thành viên](../README.md) và [kiến trúc, dữ liệu trao đổi giữa các bước](02_kien_truc_va_du_lieu.md).
