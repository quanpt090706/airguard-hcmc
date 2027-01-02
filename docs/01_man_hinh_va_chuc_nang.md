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

Trang là **bài trình bày sáu chặng**, chạy như video: code thật bên trái, hoạt ảnh ở giữa, lời giải thích bên phải. Trang không có bộ chọn trạm nên sidebar được ẩn.

![Màn hình Thử tay ở câu về lỗi cảm biến](assets/man-hinh/04-thu-tay.png)

| Chức năng | Mô tả |
| --- | --- |
| Rút gọn / Đầy đủ | 8 câu hỏi (khoảng 4 phút rưỡi) hoặc đủ 27 câu (gần 16 phút). |
| Timeline | Mỗi câu hỏi một chấm. Rê chuột để xem câu hỏi, bấm để nhảy tới. Nút ở cuối chuyển giữa timeline chính và timeline chi tiết của chặng. |
| Lùi, Chạy lại, Chạy, Bước tiếp | Điều khiển bài trình bày. Phím cách để chạy hoặc dừng, mũi tên trái và phải để chuyển đoạn. |
| Dữ liệu mô phỏng | Cho biết ngày mô phỏng có những trường hợp nào, bấm để tới câu xử lý trường hợp đó. |
| Nhãn ở góc khung hình | **Ngày mô phỏng**, **Số liệu thật** hoặc **Hình minh họa**, cho biết số đang xem từ đâu ra. |
| Thử điều kiện | Ở câu cuối, kéo thanh để xem dự báo đổi theo PM2.5, gió, mưa, nhiệt độ hoặc độ ẩm. |

**Dữ liệu mô phỏng.** 24 giờ đầu vào là số dựng sẵn trong `app/journey/mock_day.py`, có đủ ba trường hợp: ô trống lúc 02:00, lỗi cảm biến lúc 14:00 và đỉnh PM2.5 được giữ lúc 20:00. Ngưỡng, code xử lý và model đều là thật. Ngày mô phỏng không có số thật để chấm, nên mọi con số về sai số lấy từ tập Test, và câu về dự báo sai dùng một ca thật ở trạm 3.

![Ba trường hợp có trong ngày mô phỏng](assets/man-hinh/05-thu-tay-lam-sach.png)

Số liệu được dựng trước vào `app/journey/journey.html`. Sau khi huấn luyện lại model hoặc sửa file trong `app/journey`, chạy lại `python app/journey/build.py`.

Bản tính tay trên 10 dòng dữ liệu nằm ở [notebooks/02_chay_tay_10_dong.ipynb](../notebooks/02_chay_tay_10_dong.ipynb).
