# 1. Màn hình và chức năng

Dashboard có bốn màn hình, chuyển qua lại bằng thanh tab phía trên. Số trong bảng của mỗi màn hình khớp với số vàng trên ảnh.

> Mọi con số trong ảnh là **kết quả thật** của model trên tập Test, chụp ở Trạm 4 · Bình Thạnh, 10/06/2021 16:00. Khi chụp lại, dùng cùng trạm và thời điểm để dễ đối chiếu.

## 1.0 Chung cho mọi màn hình

- **Thanh tab:** Dự báo → Phát lại → So sánh model → Thử tay.
- **Cột trái** chứa các bộ chọn. Trạm, ngày, giờ và mốc dự báo được **dùng chung**: chọn ở màn này thì sang màn khác vẫn giữ nguyên.
- **Thiếu file kết quả** thì app hiện các lệnh cần chạy theo thứ tự, thay vì báo lỗi.
- **Giờ không có dự báo** (thiếu số đo để tính đủ 24 giờ, hoặc thiếu số thật để chấm) thì app báo và gợi ý giờ gần nhất có dự báo.
- **Màu cố định cho từng chất:** PM2.5 cam, NO₂ xanh lam, O₃ xanh ngọc. Màu vàng chỉ dùng cho cảnh báo.
- **Ngày chọn được** chỉ nằm trong tập Test, là phần dữ liệu model không được học.

## 1.1 Dự báo

![Màn hình Dự báo với 7 chức năng được đánh số](assets/man-hinh/01-du-bao.png)

| Số | Chức năng | Mô tả |
| --- | --- | --- |
| 1 | Chọn trạm | Một trong 6 trạm quan trắc. |
| 2 | Chọn ngày và giờ hiện tại | Thời điểm phát hành dự báo. Model chỉ dùng dữ liệu đến giờ này. |
| 3 | Chọn mốc dự báo | 1, 6 hoặc 24 giờ. Thẻ số và phần tóm tắt đổi theo mốc này. |
| 4 | Thẻ số của ba chất | Dự báo ở mốc đã chọn, khoảng dao động 80% (ô màu), chênh lệch so với hiện tại và đường 24 giờ qua. |
| 5 | Biểu đồ 24 giờ qua và dự báo | Đường trắng là số đo. Chấm là dự báo ở từng mốc, vạch đứng là khoảng dao động 80%. Nét đứt chỉ để nối các mốc, **không phải** dự báo giữa hai mốc. Vòng vàng là số đo bất thường. |
| 6 | Chọn chất cho biểu đồ | PM2.5, NO₂ hoặc O₃. |
| 7 | Tóm tắt | Đọc kết quả bằng lời: dự báo ở mốc đã chọn, các mốc còn lại, tình trạng số đo và tên model. |

**Cảnh báo số đo** có hai mức:
- **Cần kiểm tra:** số đo ở đúng giờ hiện tại cao bất thường so với giờ trước. Phải chờ số đo giờ sau mới biết là lỗi cảm biến hay ô nhiễm thật.
- **Nghi lỗi:** số đã tăng vọt rồi về lại ngay giờ sau. Số này bị loại khỏi dữ liệu học và không dùng khi chấm điểm. Ô nhiễm cao kéo dài nhiều giờ là ô nhiễm thật, được giữ lại.

## 1.2 Phát lại

![Màn hình Phát lại với 7 chức năng được đánh số](assets/man-hinh/02-phat-lai.png)

| Số | Chức năng | Mô tả |
| --- | --- | --- |
| 1 | Chọn ngày bắt đầu | Đổi ngày thì vị trí phát quay về 00:00 của ngày đó. Trạm và mốc dự báo chọn như màn Dự báo. |
| 2 | Tốc độ | 1, 2 hoặc 4 giờ dữ liệu mỗi giây. |
| 3 | Phát / Tạm dừng | Tự tiến từng giờ, dừng ở giờ cuối cùng có dữ liệu. |
| 4 | Lùi, tiến 1 giờ và thanh thời gian | Đi từng bước hoặc kéo tới giờ bất kỳ. |
| 5 | Biểu đồ dự báo và số đo | Số đo chỉ hiện đến giờ đang phát. Đường chấm là dự báo đã phát hành trước đó, đặt tại giờ đích đã tới để đối chiếu với số đo. |
| 6 | Cảnh báo số đo | Các số đo bất thường trong 24 giờ qua, theo hai mức ở mục 1.1. |
| 7 | Sai số từ lúc bắt đầu | MAE của model và của cách **giữ số hiện tại**, tính trên các dự báo đã biết kết quả từ ngày bắt đầu. Model có MAE nhỏ hơn nghĩa là dự báo sát số thật hơn. |

## 1.3 So sánh model

![Màn hình So sánh model với 7 chức năng được đánh số](assets/man-hinh/03-so-sanh-model.png)

| Số | Chức năng | Mô tả |
| --- | --- | --- |
| 1 | Chọn trạm | Một trạm hoặc gộp tất cả các trạm. |
| 2 | Chọn chỉ số | MAE, RMSE hoặc R², áp dụng cho biểu đồ (4) và bảng (5). |
| 3 | Chọn mốc dự báo | Áp dụng cho bảng (5), bảng (6) và hai ô số (7). |
| 4 | Học chung giảm sai số bao nhiêu? | Trả lời câu hỏi chính của đồ án. Mỗi cột là mức Random Forest chung tốt hơn ba Random Forest riêng, theo từng chất và mốc. Trên 0 là học chung tốt hơn. |
| 5 | Bảng mọi model | Chỉ số đã chọn của 10 model ở mốc đã chọn. Dòng tô màu là Random Forest chung, model của câu hỏi nghiên cứu. |
| 6 | Bảng Random Forest chung | MAE, RMSE, R² và tỉ lệ giá trị thật nằm trong khoảng 80% của từng chất. Tỉ lệ gần 80% nghĩa là khoảng dao động đáng tin. |
| 7 | Trạm có sai số cao nhất và số mẫu kiểm thử | Trạm khó dự báo nhất với Random Forest chung, và số mẫu Test đã dùng để chấm. |

**Cách đọc chỉ số:** MAE là độ lệch trung bình, tính bằng µg/m³. RMSE phạt nặng hơn các lần lệch lớn. Hai chỉ số này càng thấp càng tốt. R² càng gần 1 càng tốt.

## 1.4 Thử tay

Trang này theo **một dòng dữ liệu** qua sáu chặng, từ số đo đến dự báo. Mỗi chặng ghi việc đang làm, số liệu trước và sau, file code và lúc chạy.

![Màn hình Thử tay ở chặng 6 với 7 chức năng được đánh số](assets/man-hinh/04-thu-tay.png)

| Số | Chức năng | Mô tả |
| --- | --- | --- |
| 1 | Chọn dữ liệu | Trạm, ngày, giờ và mốc dự báo, dùng chung với màn Dự báo. |
| 2 | Điều kiện giả định | Thanh trượt cho PM2.5 hiện tại, tốc độ gió, lượng mưa, nhiệt độ và độ ẩm. Mỗi thanh bắt đầu và đặt lại về số đo thật, làm tròn một chữ số thập phân. Kéo thanh làm đổi chặng 3 đến 6; chặng 1 và 2 là số đo thật nên giữ nguyên. |
| 3 | Thanh sáu chặng | Bấm thẳng vào một chặng, hoặc dùng **Lùi** và **Bước tiếp**. |
| 4 | Cách tính kết quả | Số cuối, chênh lệch so với dự báo gốc, phép trộn Random Forest với baseline, khoảng 80% và số thật sau đó. Số thật chỉ hiện khi chưa đổi điều kiện. |
| 5 | Biểu đồ gốc và giả định | Thanh xám là dự báo gốc, thanh màu là dự báo giả định. |
| 6 | Điều đã thay đổi và lưu kịch bản | Liệt kê các điều kiện đã kéo và lưu kết quả vào bảng để so sánh. Bảng mất khi tải lại trang. |
| 7 | Đặt lại | Đưa mọi thanh về số đo thật. |

| Chặng | Người xem thấy gì |
| --- | --- |
| 1. Dữ liệu vào | Số đo của trạm và thời tiết là hai bảng riêng, ghép thành một bảng 24 giờ. |
| 2. Làm sạch | Đường trước và sau khi sửa, kèm từng ô đã đổi. Bấm **Xem ví dụ có lỗi cảm biến** để mở một giờ có số đo bị sửa. |
| 3. Đặc trưng | 24 giờ thành một dòng 63 con số. Kéo thanh thì ô bị đổi hiện dạng "cũ → mới". |
| 4. Chuẩn hóa | Cùng một đặc trưng ở đơn vị gốc và sau khi đưa về thang chung. |
| 5. Model đoán | Dự báo của từng model, gồm Linear Regression, cho ba chất. Linear nhận 63 đặc trưng gốc và tự chuẩn hóa bên trong. |
| 6. Kết quả | Phép trộn ra con số cuối cùng, như ảnh trên. |

![Chặng 2: số đo 62,5 lúc 08:00 bị nghi lỗi và được thay bằng 21,4](assets/man-hinh/05-thu-tay-lam-sach.png)

Trong ảnh trên có hai đỉnh nhưng chỉ sửa một. Đỉnh 08:00 (21,4 → 62,5 → 19,3) về gần mức cũ ngay giờ sau nên bị nghi lỗi. Đỉnh 15:00 (13,8 → 71,6 → 24,7) vẫn cách mức cũ 10,9, vượt dung sai 3,3 học từ Train, nên chưa đủ căn cứ và được giữ.

App hiện **cảnh báo vàng** khi một giá trị nằm ngoài min–max của các mẫu Train tại trạm đó, hoặc khi tổ hợp điều kiện hiếm gặp (có mưa mà độ ẩm dưới 60%). Cảnh báo cũng có thể xuất hiện với số đo thật không đổi. Khi đó dự báo kém tin cậy.
