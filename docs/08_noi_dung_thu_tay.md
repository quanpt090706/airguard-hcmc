# Nội dung sáu chặng của trang Thử tay

Tài liệu này là nguồn nội dung để thiết kế lại trang **Thử tay**. Ba trang còn lại giữ nguyên.

## Cách đọc

Mỗi chặng gồm vài câu hỏi nối tiếp nhau. Mỗi câu hỏi có ba phần, ứng với ba cột trên màn hình:

- **Lời thuyết trình** (cột phải): mỗi đoạn văn là một nhịp. Đến nhịp nào thì đoạn đó sáng lên, đoạn đã nói mờ đi.
- **Hình** (cột giữa): trạng thái đầu → trạng thái cuối của từng nhịp.
- **Code** (cột trái): file, hàm và dòng cần tô sáng. Số dòng theo nhánh `main` tại `c6edb3f`, đường dẫn tính từ `src/airguard/`. Khi code trang, nên lấy vị trí theo tên hàm để không lệch khi file thay đổi.

Nhãn dữ liệu dùng trên hình:

- **Số thật**: đọc từ dữ liệu hoặc kết quả của dự án.
- **Minh họa**: số tự đặt để giải thích cơ chế, phải ghi rõ trên hình.

Nồng độ và sai số tính bằng µg/m³.

> **Đã đổi khi đưa vào app.** Trang dùng một ngày mô phỏng có đủ các trường hợp thay cho hai kịch bản thật dưới đây. Ý của từng câu hỏi giữ nguyên, nhưng các con số trên trang khác với tài liệu này. Lời đang dùng nằm ở `app/journey/scenes.js`.

## Hai kịch bản

Không có cửa sổ 24 giờ nào trong Test vừa có ô thiếu vừa có lỗi cảm biến, nên cần hai kịch bản.

| | Kịch bản A · mặc định | Kịch bản B |
| --- | --- | --- |
| Trạm, giờ phát | Trạm 4 · Bình Thạnh, 03:00 01/06/2021 | Trạm 3 · Tân Phú, 08:00 16/06/2021 |
| Dữ liệu vào | 04:00 31/05 đến 03:00 01/06 | 09:00 15/06 đến 08:00 16/06 |
| Ô thiếu | Không có | 19:00 15/06, thiếu cả PM2.5, NO₂, O₃ |
| Lỗi cảm biến | PM2.5 lúc 08:00 31/05: 21,4 → **62,5** → 19,3 | Không có |
| Đỉnh được giữ | PM2.5 lúc 15:00 31/05: 13,8 → **71,6** → 24,7 | O₃ lúc 13:00 15/06: 15,3 → **122,4** → 139,8 |
| Dùng để nói về | Lỗi cảm biến, đặc trưng, kết quả | Điền ô thiếu, giới hạn của dự báo |

Ở kịch bản A, bước điền ô thiếu vẫn hiện, ghi "Không phát sinh trong 24 giờ này" và được tích xanh. Kịch bản B làm tương tự với bước lỗi cảm biến.

---

# Chặng 1 · Dữ liệu vào

## 1.1 Nhóm muốn dự báo điều gì?

**Lời thuyết trình**

Đứng ở một trạm lúc này, nhóm muốn biết không khí sẽ ra sao sau 1 giờ, 6 giờ và 24 giờ nữa.

Mỗi lần dự báo trả lời cho ba chất: PM2.5, NO₂ và O₃. Ba chất nhân ba mốc là chín con số cho một trạm tại một thời điểm.

Để đoán được chín con số đó, chỉ biết nồng độ hiện tại là chưa đủ. Nhóm nhìn lại 24 giờ vừa qua, vì không khí lúc này phụ thuộc vào những gì vừa xảy ra.

Đây là dữ liệu lịch sử năm 2021 và 2022, không phải số đo trực tiếp của hôm nay.

**Hình.** Trục thời gian có vạch "hiện tại". Bên trái hiện dần 24 giờ đã biết, bên phải hiện ba mốc +1, +6, +24 với ba chấm màu ở mỗi mốc.

**Code.** `config.py`: `HORIZONS`, `HISTORY_HOURS`, `POLLUTANTS`, `STATIONS`.

## 1.2 Vì sao cần đến hai nguồn dữ liệu?

**Lời thuyết trình**

Nguồn thứ nhất là HealthyAir, số đo của sáu trạm ở TP.HCM từ tháng 02/2021 đến tháng 06/2022. Đây là nơi có ba chất mà nhóm cần dự báo.

Nhưng nếu chỉ nhìn nồng độ, model biết bụi đang tăng mà không biết trời đang mưa hay lặng gió. Vì vậy nhóm lấy thêm nhiệt độ, độ ẩm, gió và mưa từ Open-Meteo, theo tọa độ từng trạm.

Gộp lại, mỗi giờ có bảy biến: ba chất ô nhiễm và bốn biến thời tiết.

Việc thêm thời tiết là giả thuyết của nhóm. Nhóm đã chuẩn bị thí nghiệm bỏ dần từng nhóm biến để kiểm tra, nhưng chưa có kết quả, nên chưa nói rằng thời tiết làm dự báo tốt hơn.

**Hình.** Hai khối nguồn xuất hiện lần lượt, mỗi khối mở ra các biến của mình. Cuối cùng gom thành hàng bảy ô.

**Code.** `data/load.py` → `load_healthyair()` (28–36); `data/weather.py` → `read_open_meteo()` (69–74).

**Nếu được hỏi thêm.** Thời tiết là dữ liệu ERA5 theo ô lưới, không phải trạm đo tại chỗ. Trạm 2 và trạm 3 nằm chung một ô lưới, nên thời tiết của hai trạm gần như giống nhau.

## 1.3 52.548 dòng đã đủ mọi giờ chưa?

**Lời thuyết trình**

File gốc có 52.548 dòng. Nghe thì nhiều, nhưng con số này không cho biết giờ nào đã bị mất.

Nhóm trải dữ liệu của từng trạm lên một lưới giờ liên tục. Lúc này mới thấy phải có 69.515 giờ, tức là 16.967 giờ không có dòng nào.

Nhóm không bỏ qua các giờ trống đó. Nếu xóa 10:00 thì 09:00 và 11:00 đứng cạnh nhau, và khi lấy "3 giờ trước" chương trình sẽ lấy nhầm giờ.

Vì vậy giờ trống vẫn được giữ chỗ, chỉ là chưa có giá trị.

**Hình.**
1. Bốn dòng 08:00, 09:00, 10:00, 11:00, dòng 10:00 trống. *Minh họa.*
2. Xóa dòng 10:00, mũi tên "3 giờ trước" trỏ sai và chuyển đỏ.
3. Trả lại dòng 10:00 dưới dạng ô trống, mũi tên trỏ đúng.
4. Cột số giờ thiếu theo trạm. *Số thật:*

| Trạm | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Giờ không có dòng | 3.697 | 2.232 | 3.171 | 1.638 | 4.158 | 2.071 |

**Code.** `data/clean.py` → `to_hourly_grid()` (16–29), tô sáng `asfreq("h")`.

## 1.4 Ghép hai nguồn thế nào để không lẫn trạm, lẫn giờ?

**Lời thuyết trình**

Hai bảng không được ghép theo thứ tự dòng. Mỗi dòng tìm đúng bạn của nó bằng hai khóa: mã trạm và giờ.

Nhờ vậy, số đo của trạm 4 lúc 08:00 chỉ gặp thời tiết của trạm 4 lúc 08:00.

Nhóm giữ toàn bộ các giờ quan trắc ở bên trái. Nếu thiếu thời tiết thì ô đó để trống chứ không mất cả dòng. Chương trình cũng dừng lại nếu có khóa bị trùng.

Kết quả kiểm tra: cả 69.515 giờ đều tìm được thời tiết. Những ô còn trống chỉ nằm ở ba chất ô nhiễm.

**Hình.** Hai bảng nhỏ trượt lại gần, từng cặp dòng cùng trạm và cùng giờ sáng lên rồi nhập thành một dòng. Cuối cùng hiện bảng 24 × 7 của kịch bản đang chọn. *Số thật.*

**Code.** `data/weather.py` → `merge_weather()` (77–81), tô sáng `on=KEYS, how="left", validate="one_to_one"`; `data/prepare.py` → `prepare()` (69–114).

## 1.5 Phần nào để học, phần nào để thi?

**Lời thuyết trình**

Trước khi làm sạch, nhóm phải chia dữ liệu. Các ngưỡng ở chặng sau chỉ được học từ phần Train.

Nhóm không chia ngẫu nhiên. Nếu xáo trộn, model có thể học ngày 15/06 rồi đi dự báo ngày 10/06, tức là đã nhìn thấy tương lai.

Vì vậy dữ liệu được cắt theo thời gian: học trước, chọn cấu hình ở giữa, chấm điểm ở cuối.

Một mẫu chỉ được giữ khi cả giờ phát và giờ đích xa nhất nằm trong cùng một phần. Dự báo phát lúc 08:00 ngày 06/05 có đích 24 giờ rơi sang 07/05, nên bị loại khỏi Train.

Test dừng ở 27/07/2021 vì sau ngày đó trạm 5 không còn đủ ba chất. Dừng ở đây thì vẫn chấm được cả sáu trạm.

**Hình.** Dải thời gian chia ba màu. Một mẫu trượt tới sát biên Train, mũi tên +24 giờ vượt biên và mẫu bị gạt ra. *Số thật:*

| Phần | Thời gian (2021) | Số mẫu |
| --- | --- | ---: |
| Train | 23/02 – 06/05 | 4.517 |
| Validation | 07/05 – 31/05 | 2.676 |
| Test | 01/06 – 27/07 | 3.609 |

**Code.** `features/split.py` → `time_split()` (23–39), tô sáng `last < train_end`.

## Nhận xét cuối chặng

Nhóm đã có một bảng thống nhất: mỗi trạm, mỗi giờ một dòng, bảy biến. Ghép được hai nguồn chưa có nghĩa là dữ liệu đã sạch. Bảng vẫn còn ô trống và những con số đáng ngờ.

---

# Chặng 2 · Làm sạch

## 2.1 Nhìn vào 24 giờ này, có gì không ổn?

**Lời thuyết trình**

Đây là 24 giờ mà model sẽ dùng, mỗi hàng một giờ, mỗi cột một biến.

*Kịch bản A:* Không có ô nào trống. Nhưng cột PM2.5 có hai giờ nhảy vọt: 62,5 lúc 08:00 và 71,6 lúc 15:00.

*Kịch bản B:* Lúc 19:00, cả ba chất đều trống. Cột O₃ thì tăng từ 15,3 lên 122,4 chỉ trong một giờ.

Nhóm sẽ xử lý lần lượt từng trường hợp.

**Hình.** Ma trận 24 × 7. Ô bình thường mờ đi, ô trống và ô đáng ngờ sáng lên. Bấm vào ô nào thì chuyển đến câu hỏi tương ứng. *Số thật.*

**Code.** `journey.py` → `raw_day()` (79–84).

## 2.2 Ô trống thì điền gì, và điền đến đâu?

**Lời thuyết trình** (chạy thật ở kịch bản B)

Cách dễ nhất là lấy số gần nhất điền vào mọi ô trống. Nhưng nếu trống ba giờ liền mà điền cùng một số, model sẽ tưởng không khí đứng yên suốt ba giờ.

Nhóm đem thử trên Validation: dùng số của 1, 2 và 3 giờ trước thay cho số thật, rồi đo xem lệch bao nhiêu. Với PM2.5, sai số tăng từ 3,99 lên 5,74 rồi 6,80. NO₂ còn tăng hơn gấp đôi.

Mặt khác, nếu không điền gì thì mất nhiều giờ dùng được. Điền một giờ đưa số giờ đủ đầu vào trên Validation từ 2.751 lên 2.923.

Nhóm chọn điền tối đa một giờ: lấy lại được hơn nửa số giờ mà mức ba giờ mang lại, trong khi sai số thấp nhất.

Lúc 19:00, ba ô trống nhận giá trị của 18:00: PM2.5 là 14,3, NO₂ là 98,9 và O₃ là 92,9.

Riêng đáp án dùng để chấm điểm thì không bao giờ điền. Thiếu đáp án thì bỏ mẫu đó, vì không thể tự tạo ra sự thật để chấm chính mình.

**Hình.**
1. Chuỗi 20, trống, trống, trống, 25 được điền thành 20, 20, 20, 20, 25. *Minh họa.*
2. Ba đường sai số hiện dần theo 1, 2, 3 giờ. *Số thật:*

| Dùng số cũ | PM2.5 | NO₂ | O₃ | Giờ đủ đầu vào khi cho điền tối đa |
| --- | ---: | ---: | ---: | ---: |
| Không điền | – | – | – | 2.751 |
| 1 giờ | 3,99 | 12,64 | 13,36 | **2.923** |
| 2 giờ | 5,74 | 20,91 | 20,80 | 2.940 |
| 3 giờ | 6,80 | 27,49 | 25,34 | 3.084 |

3. Trở lại ma trận B, giá trị 18:00 trượt xuống ba ô 19:00, ô chuyển xanh.

**Code.** `data/clean.py` → `fill_inputs()` (32–39), tô sáng `ffill(limit=limit)`; `data/quality.py` → `validation_checks()` (40–68).

## 2.3 Số tăng vọt là cảm biến hỏng hay ô nhiễm thật?

**Lời thuyết trình** (chạy thật ở kịch bản A)

Lúc 07:00 PM2.5 là 21,4. Một giờ sau vọt lên 62,5. Nếu cứ thấy số cao là xóa, nhóm sẽ xóa luôn cả những đợt ô nhiễm thật, đúng thứ cần dự báo nhất.

Nhóm hỏi câu thứ nhất: mức tăng này có hiếm không? Trên Train, 99,5% các lần thay đổi giữa hai giờ liền nhau không vượt quá 26,7. Lần này tăng 41,1, nên bị đưa vào diện nghi ngờ.

Nghi ngờ chưa phải là kết luận. Câu thứ hai: giờ sau nó có quay về chỗ cũ không? Lúc 09:00 số đo là 19,3, chỉ cách mức ban đầu 2,1 và nằm trong dung sai 3,3.

Tăng vọt rồi về ngay chỗ cũ chỉ trong một giờ. Nhóm đánh dấu nghi lỗi cảm biến, che số 62,5 và dùng 21,4 của giờ trước.

Số gốc vẫn được giữ nguyên trong bảng quan trắc, kèm lý do bị đánh dấu.

**Hình.** Biểu đồ trên. Đường chạy tới 08:00 thì dừng, hiện thước đo 41,1 so với ngưỡng 26,7. Đường chạy tiếp tới 09:00, hiện dải dung sai quanh 21,4 và điểm 19,3 rơi vào trong dải. Điểm 62,5 rỗng ruột đi, đường mới nối qua 21,4. *Số thật.*

Ngưỡng học từ Train:

| | PM2.5 | NO₂ | O₃ |
| --- | ---: | ---: | ---: |
| Tăng vọt (phân vị 99,5%) | 26,7 | 78,4 | 86,1 |
| Về chỗ cũ (phân vị 75%) | 3,3 | 13,3 | 14,0 |

**Code.** `data/anomalies.py` → `fit_thresholds()` (15–23) → `flag_sensor_faults()` (26–50), tô sáng dòng `candidate = …` rồi `fault = …` → `mask_faulty()` (53–59).

## 2.4 Cũng nhảy vọt, sao lần này lại giữ?

**Lời thuyết trình**

Cùng ngày, lúc 15:00, PM2.5 nhảy từ 13,8 lên 71,6. Mức tăng 57,8 còn lớn hơn lần trước.

Nhưng giờ sau nó dừng ở 24,7, vẫn cao hơn mức cũ 10,9, vượt xa dung sai 3,3. Không khí chưa trở lại như trước.

Chưa đủ bằng chứng để nói cảm biến hỏng, nên nhóm giữ lại. Giữ lại không có nghĩa là đã chứng minh được ô nhiễm thật, chỉ là nhóm không được phép xóa khi chưa chắc.

*Kịch bản B:* O₃ tăng từ 15,3 lên 122,4, giờ sau lên tiếp 139,8. Đây cũng là đỉnh được giữ.

**Hình.** Biểu đồ dưới hiện ra, biểu đồ trên mờ đi. Cùng hai thước đo như 2.3, nhưng điểm 24,7 rơi ngoài dải dung sai. Đặt hai biểu đồ cạnh nhau để so sánh. *Số thật.*

**Code.** `data/anomalies.py` → `flag_sensor_faults()`, tô sáng `(after - before).abs().le(tolerance)`.

## 2.5 Muốn biết giờ sau, vậy có phải đã nhìn trộm tương lai?

**Lời thuyết trình**

Đây là chỗ dễ sai nhất. Muốn kết luận về 08:00 thì phải có số của 09:00.

Nên nếu đang đứng ở 08:00, chương trình chỉ được ghi "cần kiểm tra" và vẫn dùng số 62,5. Đến 09:00 mới được kết luận và sửa lại lịch sử.

Trong code, nhóm tách hai bảng: bảng đầu vào chỉ chứa những gì đã biết tại giờ phát, bảng nhãn chứa đáp án.

**Hình.** Vạch "hiện tại" đứng ở 08:00, nhãn vàng "Cần kiểm tra". Vạch dịch sang 09:00, nhãn đổi thành "Nghi lỗi" và lịch sử được sửa.

**Code.** `data/clean.py` → `model_tables()` (42–59); `data/anomalies.py` → `observations_as_of()` (62–80); `journey.py` → `cleaned_day()` (87–97).

## Nhận xét cuối chặng

Nhóm không dùng một quy tắc cho mọi trường hợp. Ô trống được điền có giới hạn, đáp án thiếu thì bỏ, còn số tăng vọt chỉ bị sửa khi có bằng chứng ở giờ sau.

Quy tắc này cố ý thận trọng: trong các giờ Train nó chỉ bắt được 1 lỗi, trong Test là 4. Nó chỉ nhận ra lỗi kéo dài đúng một giờ. Cảm biến hỏng nhiều giờ liền thì chưa phát hiện được.

---

# Chặng 3 · Đặc trưng

## 3.1 Vì sao không đưa thẳng bảng 24 giờ cho model?

**Lời thuyết trình**

Bảng 24 giờ nhân 7 biến có 168 con số. Các model của nhóm nhận một hàng số cố định, và không tự hiểu ô nào đến trước ô nào.

Dữ liệu Train gợi ý nên giữ lại điều gì. PM2.5 lúc này rất giống một giờ trước, tương quan 0,89, nhưng sau 6 giờ chỉ còn 0,49.

NO₂ thì khác: sau 6 giờ gần như không còn liên hệ, nhưng sau đúng 24 giờ lại lên 0,74. Nó lặp theo nhịp ngày.

Vì vậy nhóm tóm tắt 24 giờ thành những con số trả lời ba câu: bây giờ bao nhiêu, vài giờ trước ra sao, và mặt bằng chung thế nào.

**Hình.** Ba đường tương quan theo độ trễ. *Số thật, trung vị của sáu trạm trên Train:*

| | 1 giờ | 6 giờ | 24 giờ |
| --- | ---: | ---: | ---: |
| PM2.5 | 0,893 | 0,489 | 0,418 |
| NO₂ | 0,842 | −0,047 | 0,742 |
| O₃ | 0,879 | 0,430 | 0,649 |

**Code.** `notebooks/01_eda.ipynb`.

## 3.2 63 con số đó từ đâu ra?

**Lời thuyết trình**

Bắt đầu từ 7 giá trị hiện tại.

Nhóm nhìn lại 1, 3, 6 và 12 giờ trước. Bảy biến nhân bốn mốc là 28 số nữa.

Một thời điểm có thể tình cờ cao hay thấp, nên nhóm lấy thêm trung bình 3, 6 và 24 giờ. Bảy biến nhân ba khoảng là 21 số.

Cuối cùng là giờ trong ngày và sáu ô cho biết đang ở trạm nào. 7 + 28 + 21 + 1 + 6 = 63.

**Hình.** Ma trận 24 × 7 ở bên trái. Từng nhóm ô sáng lên rồi bay vào một hàng dài 63 ô, bộ đếm chạy 7 → 35 → 56 → 57 → 63.

**Code.** `features/build.py` → `FEATURE_COLUMNS`, `_predictors()` (43–61): vòng lặp `LAGS`, vòng lặp `WINDOWS`, rồi `calendar`.

## 3.3 Thử tính tay với PM2.5

**Lời thuyết trình** (kịch bản A)

Lúc 03:00, PM2.5 là 22,9. Một giờ trước là 25,3, ba giờ trước là 22,8.

Trung bình 3 giờ gồm cả giờ hiện tại: 25,6, 25,3 và 22,9, chia ba được 24,6.

Trung bình 24 giờ là 22,4. Nếu không sửa lỗi cảm biến ở Chặng 2, con số này sẽ là 24,1. Một ô sai đã kéo lệch cả ngày.

Nhìn vào ô "12 giờ trước": 71,6. Đó chính là đỉnh lúc 15:00 mà nhóm quyết định giữ lại. Quyết định ở chặng trước đi thẳng vào model.

**Hình.** Đường PM2.5 của kịch bản A. Mỗi đặc trưng bấm vào thì sáng đúng các điểm tạo ra nó. Ô 71,6 có đường nối ngược về Chặng 2. *Số thật:*

| Hiện tại | 1 giờ | 3 giờ | 6 giờ | 12 giờ | TB 3 giờ | TB 6 giờ | TB 24 giờ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22,9 | 25,3 | 22,8 | 24,0 | **71,6** | 24,6 | 23,5 | 22,4 |

**Code.** `features/build.py` → `_predictors()`, tô sáng `(total + current) / h`.

## Nhận xét cuối chặng

24 giờ giờ đã thành một hàng 63 số, và chín đáp án nằm riêng. 63 là số đầu vào, không phải số kết quả. Các con số này vẫn mang đơn vị khác nhau: µg/m³, °C, %, m/s và mm.

---

# Chặng 4 · Chuẩn hóa

## 4.1 Model nào cũng cần chuẩn hóa sao?

**Lời thuyết trình**

Không. Từ đây dòng dữ liệu tách làm hai nhánh.

Cây quyết định chỉ hỏi "PM2.5 có lớn hơn 30 không?". Đổi thang đo thì ngưỡng đổi theo, câu trả lời vẫn vậy. Nên nhánh cây nhận số gốc.

Ridge, Lasso và SVR cộng hoặc so khoảng cách giữa các biến, nên cần nhánh đã chuẩn hóa.

Linear Regression đi đường riêng: nó nhận số gốc, rồi tự chuẩn hóa bên trong bằng bộ số đã lưu từ Train.

**Hình.** Hàng 63 ô tách thành hai đường: "Số gốc" và "Đã chuẩn hóa". Linear rẽ từ đường số gốc và có một nút chuẩn hóa nhỏ của riêng nó.

**Code.** `journey.py` → `model_guesses()` (152–179), tô sáng `X = scaled if name in REGRESSION_MODELS else original`; `models/linear_baseline.py` → `predict_linear()` (23–37).

## 4.2 Ozone 77 và gió 1,4, số nào lớn hơn?

**Lời thuyết trình**

Câu hỏi này vô nghĩa, vì hai số khác đơn vị. Nhưng một số model chỉ nhìn thấy độ lớn, và sẽ coi ozone quan trọng hơn chỉ vì nó có số to.

Nhóm đổi mọi số sang cùng một câu hỏi: nó lệch bao nhiêu so với mức thường thấy? Lấy số gốc trừ trung bình, rồi chia cho độ lệch chuẩn.

PM2.5 là 22,9, trung bình Train là 23,1, nên sau chuẩn hóa chỉ là −0,01: một giờ rất bình thường. Ozone thành −0,34, gió thành −0,92. Hóa ra gió mới là thứ lệch hơn.

Còn ô "PM2.5 12 giờ trước" thì vọt lên **+4,27**, số lệch nhất trong cả 63 đặc trưng. Đỉnh 71,6 hiện nguyên hình.

**Hình.** Các thanh số gốc dài ngắn lộn xộn, co về cùng một trục có vạch 0 ở giữa. Riêng thanh +4,27 vươn hẳn ra ngoài. *Số thật, kịch bản A:*

| | PM2.5 | O₃ | Gió | PM2.5 12 giờ trước |
| --- | ---: | ---: | ---: | ---: |
| Số gốc | 22,92 | 77,21 | 1,39 | 71,56 |
| Trung bình Train | 23,07 | 90,26 | 2,17 | 23,58 |
| Độ lệch chuẩn Train | 10,23 | 38,62 | 0,85 | 11,23 |
| Sau chuẩn hóa | −0,01 | −0,34 | −0,92 | **+4,27** |

**Code.** `features/split.py` → `fit_scaler()` (121–125); `journey.py` → `scaled_rows()` (109–114).

## 4.3 Trung bình đó lấy từ đâu?

**Lời thuyết trình**

Chỉ từ 4.517 mẫu Train. Validation và Test dùng lại đúng bộ số đó.

Nếu tính trung bình trên cả Test thì đề thi đã lọt vào phòng ôn. Điểm sẽ đẹp hơn thực tế mà không ai nhận ra.

**Hình.** Ba khối Train, Validation, Test. Chỉ Train có mũi tên đi vào "học trung bình, độ lệch chuẩn". Sau đó cả ba cùng nhận mũi tên đi ra.

**Code.** `features/split.py` → `_scaler_stats()` (128–134), `load_dataset()` (151–167).

## Nhận xét cuối chặng

Chuẩn hóa không làm dữ liệu đúng hơn, chỉ làm các biến nói cùng một ngôn ngữ. Và nó chỉ cần thiết với những model so độ lớn giữa các biến.

---

# Chặng 5 · Model đoán

Chặng này là sơ đồ cây. Mỗi nhánh bấm vào thì cả ba cột đổi theo.

```text
63 đặc trưng ─┬─ Số gốc ───────┬─ Cây quyết định
              │                ├─ Random Forest chung
              │                ├─ Random Forest riêng
              │                └─ Linear (tự chuẩn hóa)
              └─ Đã chuẩn hóa ─┬─ Ridge
                               ├─ Lasso
                               └─ SVR
Số đo đã có ──────────────────┬─ Giữ số hiện tại
(không qua 63 đặc trưng)      └─ Số cùng giờ ngày gần nhất
```

## 5.1 Không dùng học máy thì đoán được đến đâu?

**Lời thuyết trình**

Trước khi dùng model, nhóm đặt ra hai cách đoán mà ai cũng làm được.

Cách một: giữ nguyên số hiện tại. Bây giờ 22,9 thì giờ sau cũng 22,9.

Cách hai: lấy số cùng giờ của ngày gần nhất. Muốn đoán 04:00 hôm nay thì nhìn 04:00 hôm qua, là 15,9.

Hai cách này là vạch xuất phát. Model phức tạp mà không vượt qua được thì không đáng dùng.

**Hình.** Đường PM2.5 với hai mũi tên: một mũi kéo ngang từ hiện tại, một mũi nhảy từ cùng giờ hôm trước. *Số thật.*

**Code.** `models/baselines.py` → `persistence_forecast()` (35–41), `same_hour_forecast()` (44–67).

## 5.2 Từ một cây đến cả khu rừng

**Lời thuyết trình**

Cây quyết định hỏi liên tiếp những câu có hoặc không, đến lá thì đưa ra con số. Dễ hiểu, nhưng đổi dữ liệu một chút là cây có thể khác hẳn.

Random Forest trồng 320 cây, mỗi cây học từ một mẫu dữ liệu rút ngẫu nhiên khác nhau, rồi lấy trung bình. Cây này sai thì có cây khác bù lại.

Nhóm thử 8 cấu hình với 96 cây cho nhanh, lấy 2 cấu hình tốt nhất học lại với 320 cây, rồi mới chọn. Tất cả trên phần đầu Validation, không dùng Test.

**Hình.** Một cây với đường đi sáng lên từ gốc tới lá. Nhân ra nhiều cây, mỗi cây nhả một số, các số gộp thành trung bình. *Minh họa.*

**Code.** `models/trees.py` → `fit_tree_multi()` (33–41), `fit_rf_multi()` (44–52); `models/train_trees.py` → `tune_model()` (103–153).

## 5.3 Học chung ba chất có tốt hơn học riêng?

**Lời thuyết trình**

Đây là câu hỏi chính của đồ án. Ba chất cùng chịu ảnh hưởng của thời tiết và giờ giấc, nên nhóm đoán rằng học chung sẽ giúp chúng bổ sung cho nhau.

Nhóm làm hai phương án với cùng dữ liệu. Một rừng đoán cả ba chất, và ba rừng mỗi rừng lo một chất.

Kết quả không như mong đợi. Trên Test, học chung chỉ giảm sai số ở 2 trong 9 trường hợp: PM2.5 và NO₂ ở mốc 24 giờ, và mức giảm chỉ từ 0,6% đến 2,6%.

Ở mốc 1 giờ, học chung còn kém rõ: PM2.5 sai hơn 19,9%. Một cách hiểu là ở mốc gần, mỗi chất phụ thuộc chủ yếu vào chính nó.

Nhóm báo cáo đúng như vậy. Giả thuyết không được ủng hộ cũng là một kết quả.

**Hình.** Trái: một rừng ra ba mũi tên. Phải: ba rừng, mỗi rừng một mũi tên. Sau đó hiện lưới 3 × 3, ô xanh là học chung tốt hơn. *Số thật, mức giảm MAE của học chung so với học riêng:*

| | 1 giờ | 6 giờ | 24 giờ |
| --- | ---: | ---: | ---: |
| PM2.5 | −19,9% | −18,4% | **+0,6%** |
| NO₂ | −14,9% | −6,1% | **+2,6%** |
| O₃ | −8,2% | −1,7% | −0,4% |

**Code.** `models/trees.py` → `fit_rf_multi()` (44–52) và `fit_rf_single()` (55–66), đặt cạnh nhau.

**Nếu được hỏi thêm.** Độ quan trọng đặc trưng hợp với cách hiểu trên: ở mốc 1 giờ, rừng riêng của mỗi chất dựa 65–68% vào chính giá trị hiện tại của chất đó.

## 5.4 Nhánh hồi quy học thế nào?

**Lời thuyết trình**

Linear gán cho mỗi đặc trưng một trọng số, nhân vào rồi cộng lại: `y = b + w₁x₁ + … + w₆₃x₆₃`. Học nghĩa là tìm bộ trọng số ít sai nhất.

Nhưng nhiều đặc trưng gần giống nhau, như PM2.5 hiện tại và trung bình 3 giờ. Trọng số dễ bị đẩy lên quá lớn để bù trừ lẫn nhau.

Ridge phạt trọng số lớn, nên kéo tất cả nhỏ lại. Lasso phạt theo cách khác, có thể đưa hẳn một số trọng số về 0.

SVR bỏ qua những sai lệch nhỏ trong một dải cho phép, và dùng nhân RBF nên học được quan hệ cong. Mỗi SVR chỉ đoán được một chất, nên mỗi mốc cần ba model.

**Hình.** Bấm từng model: Linear hiện 63 thanh trọng số; Ridge làm các thanh co lại; Lasso làm vài thanh biến mất; SVR hiện đường cong nằm trong một dải. *Minh họa.*

**Code.** `models/linear.py` → `choose_best()` (25–42), `fit_ridge()` (45–47), `fit_lasso()` (50–52), `fit_svr()` (55–57).

## 5.5 Cùng một hàng số, mỗi model nói gì?

**Lời thuyết trình** (kịch bản A, mốc 1 giờ)

Giờ nhóm đưa cùng 24 giờ dữ liệu này cho tất cả. Với PM2.5, phần lớn đoán quanh 20 đến 23. Chỉ "cùng giờ hôm trước" lệch hẳn, 15,9.

Số đo thật lúc 04:00 là 26,5. Tất cả đều đoán thấp.

Một giờ không nói lên model nào giỏi. Muốn kết luận thì phải chấm trên cả 3.609 mẫu.

**Hình.** Các nhánh thắp sáng lần lượt, mỗi nhánh nhả ba số. Các số thả xuống cùng một trục để so, số thật hiện sau cùng. Đây là điểm **so sánh**, vẽ nét đứt, các số không trộn vào nhau. *Số thật:*

| Model | PM2.5 | NO₂ | O₃ |
| --- | ---: | ---: | ---: |
| Cây quyết định | 22,7 | 47,7 | 64,3 |
| Random Forest chung | 22,4 | 53,4 | 70,5 |
| Random Forest riêng | 23,1 | 58,8 | 75,2 |
| Linear | 21,1 | 55,0 | 74,8 |
| Ridge | 21,3 | 55,1 | 74,7 |
| Lasso | 22,2 | 54,4 | 72,8 |
| SVR | 20,4 | 69,1 | 82,5 |
| Giữ số hiện tại | 22,9 | 56,6 | 77,2 |
| Cùng giờ ngày gần nhất | 15,9 | 61,1 | 78,0 |
| **Số đo thật** | **26,5** | **59,3** | **76,0** |

**Code.** `journey.py` → `load_models()` (117–123), `model_guesses()` (152–179), `baseline_guesses()` (138–149).

## Nhận xét cuối chặng

Chín cách đoán, chín câu trả lời, và không cách nào luôn đúng nhất. Model đã được huấn luyện từ trước; trang này chỉ nạp model đã lưu và đưa dữ liệu vào.

---

# Chặng 6 · Kết quả

## 6.1 Chọn một, hay kết hợp?

**Lời thuyết trình**

Random Forest giỏi nhận ra thay đổi, còn cách đoán đơn giản thì rất vững khi không khí ít biến động. Nhóm không bắt buộc phải chọn một bên.

Nhóm trộn hai bên theo tỷ lệ: `dự báo = w × Random Forest + (1 − w) × cách đơn giản`.

Tỷ lệ w được thử từ 0 đến 1, mỗi bước 0,1, riêng cho từng chất và từng mốc. Việc chọn dùng 1.151 mẫu đầu Validation và chốt trước khi chấm Test.

**Hình.** Hai cột màu đổ vào một cột chung, thanh trượt w chạy từ 0 đến 1 rồi dừng ở mức đã chọn. *Số thật, phần của Random Forest:*

| | 1 giờ | 6 giờ | 24 giờ |
| --- | --- | --- | --- |
| PM2.5 | 10% RF riêng + giữ số hiện tại | 50% RF riêng + giữ số hiện tại | 20% RF chung + giữ số hiện tại |
| NO₂ | 90% RF riêng + cùng giờ | 80% RF riêng + cùng giờ | 80% RF chung + giữ số hiện tại |
| O₃ | 90% RF riêng + cùng giờ | 60% RF chung + cùng giờ | 50% RF chung + giữ số hiện tại |

**Code.** `models/train_trees.py` → `select_blends()` (253–319); `journey.py` → `final_result()` (182–205), tô sáng `weight * forest.base + (1 - weight) * baseline.base`.

## 6.2 PM2.5 chỉ dùng 10% Random Forest, vậy học máy để làm gì?

**Lời thuyết trình**

Con số này trông lạ, nhưng nó nói đúng bản chất: trong một giờ, PM2.5 gần như không kịp đổi. Giữ nguyên số hiện tại đã sai rất ít, 3,08. Trộn thêm 10% Random Forest chỉ giảm còn 3,05.

Học máy có ích khi nhìn xa hơn và với chất thay đổi mạnh. NO₂ sau 6 giờ, giữ số hiện tại sai 32,1, còn bản kết hợp sai 13,5.

Nhưng không phải công của riêng Random Forest. Với NO₂ sau 6 giờ, chỉ lấy số cùng giờ hôm trước cũng đã giảm sai số còn 14,6.

Nhóm để dữ liệu quyết định tỷ lệ, thay vì mặc định học máy phải chiếm phần lớn.

**Hình.** Hai cặp cột cạnh nhau: PM2.5 mốc 1 giờ gần như bằng nhau, NO₂ mốc 6 giờ chênh rõ. *Số thật, MAE trên Test:*

| | Giữ số hiện tại | Cùng giờ | RF kết hợp |
| --- | ---: | ---: | ---: |
| PM2.5, 1 giờ | 3,08 | 6,46 | **3,05** |
| PM2.5, 6 giờ | 6,88 | 6,22 | **6,14** |
| PM2.5, 24 giờ | 6,21 | 6,21 | **6,00** |
| NO₂, 1 giờ | 9,94 | 14,98 | **8,84** |
| NO₂, 6 giờ | 32,05 | 14,60 | **13,47** |
| NO₂, 24 giờ | 14,56 | 14,56 | **13,62** |
| O₃, 1 giờ | 11,45 | 17,85 | **10,12** |
| O₃, 6 giờ | 28,89 | 17,30 | **16,23** |
| O₃, 24 giờ | 17,72 | 17,72 | **16,38** |

## 6.3 Ra được con số cuối cùng

**Lời thuyết trình** (kịch bản A, mốc 1 giờ)

PM2.5: 10% của 23,1 cộng 90% của 22,9, được 22,9.

NO₂: 90% của 58,8 cộng 10% của 61,1, được 59,0. O₃: 90% của 75,2 cộng 10% của 78,0, được 75,5.

Đối chiếu với số đo thật một giờ sau: NO₂ là 59,3 và O₃ là 76,0, rất sát. PM2.5 là 26,5, nhóm đoán thấp 3,5.

**Hình.** Ba thẻ kết quả. Số của hai bên bay vào công thức, ra dự báo, rồi chấm số thật hiện lên sau cùng. *Số thật:*

| | Dự báo | Khoảng 80% | Số đo thật |
| --- | ---: | ---: | ---: |
| PM2.5 | 22,9 | 17,3 – 28,6 | 26,5 |
| NO₂ | 59,0 | 41,4 – 76,6 | 59,3 |
| O₃ | 75,5 | 57,7 – 93,2 | 76,0 |

**Code.** `journey.py` → `final_result()` (182–205).

## 6.4 Tin được con số này đến đâu?

**Lời thuyết trình**

Một con số đứng một mình dễ làm người ta tin quá mức. Nên nhóm luôn đưa kèm một khoảng.

Độ rộng của khoảng lấy từ sai số trên 1.384 mẫu cuối Validation, phần không dùng để chọn tỷ lệ trộn. Nhóm xếp sai số từ nhỏ đến lớn rồi lấy mức bao được 80%.

Với PM2.5 sau 1 giờ, độ rộng là 5,7 về mỗi phía. Nồng độ không thể âm, nên cận dưới dừng ở 0.

Khi chấm trên Test, khoảng này chứa số thật từ 82% đến 92% số lần. Hơi rộng hơn mục tiêu 80%.

**Hình.** Các sai số xếp thành hàng từ thấp đến cao, vạch dừng ở vị trí 80%. Độ rộng đó áp vào hai bên dự báo.

**Code.** `evaluation/intervals.py` → `fit_interval_width()` (14–23), `apply_interval()` (26–30).

## 6.5 Khi nào thì nhóm đoán sai?

**Lời thuyết trình** (kịch bản B, mốc 6 giờ)

Nhóm không chỉ chọn ví dụ đẹp. Cùng trạm 3, dự báo 6 giờ sau cho NO₂ là 67,7, O₃ là 115,3. Số đo thật chỉ là 0,1 và 9,7.

Vì sao sai xa như vậy? Một phần dự báo lấy từ cùng giờ hôm trước, đúng lúc O₃ vọt lên 139,8 và NO₂ lên 104,3. Hôm sau chuyện đó không lặp lại.

Random Forest cũng không cứu được: nó đoán O₃ là 99,0. Cả hai bên cùng sai thì trộn lại vẫn sai, và khoảng 80% cũng trượt.

Nhìn trên cả tập Test, PM2.5 ở mốc 6 và 24 giờ có R² âm, tức là kém hơn việc luôn đoán bằng trung bình. Đây là giới hạn thật của đồ án.

**Hình.** Đường O₃ của trạm 3, mũi tên từ 14:00 hôm trước kéo sang 14:00 hôm nay, rồi số thật rơi xuống gần 0. *Số thật:*

| R² của RF kết hợp | 1 giờ | 6 giờ | 24 giờ |
| --- | ---: | ---: | ---: |
| PM2.5 | 0,486 | **−0,140** | **−0,271** |
| NO₂ | 0,858 | 0,710 | 0,688 |
| O₃ | 0,746 | 0,429 | 0,437 |

**Code.** `evaluation/metrics.py` → `regression_metrics()` (16–22).

## 6.6 Nếu lúc đó PM2.5 là 60 thì sao?

**Lời thuyết trình** (kịch bản A)

Giờ thử đổi một điều kiện: PM2.5 hiện tại từ 22,9 lên 60. Chỉ 4 trong 63 đặc trưng đổi theo: giá trị hiện tại và ba trung bình. Các giờ đã qua thì không đổi được.

Dự báo sau 1 giờ nhảy từ 22,9 lên 59,2, gần như đi theo số mới. Điều này dễ hiểu, vì 90% dự báo là giữ số hiện tại.

Sau 6 giờ chỉ còn 44,7. Model cho rằng mức cao đó sẽ hạ dần.

Thử tăng gió từ 1,4 lên 8 m/s, PM2.5 sau 1 giờ gần như đứng yên. Model không dựa nhiều vào gió ở mốc gần.

Đây là cách model phản ứng, không phải bằng chứng rằng gió hay mưa gây ra thay đổi ngoài đời. Khi đã đổi điều kiện, số đo thật của hôm đó cũng không còn dùng để chấm được nữa.

**Hình.** Kéo thanh, bốn ô trong hàng 63 sáng lên, tín hiệu chạy qua Chặng 4 và 5 rồi thẻ kết quả đổi số. Dự báo gốc giữ màu xám bên cạnh. Ẩn số đo thật khi có điều kiện đã đổi. *Số thật, PM2.5:*

| Đổi | 1 giờ | 6 giờ | 24 giờ |
| --- | --- | --- | --- |
| Không đổi | 22,9 | 24,2 | 23,8 |
| PM2.5 → 60 | 59,2 | 44,7 | 53,8 |
| Gió → 8 m/s | 22,9 | 24,5 | 23,9 |

**Code.** `models/trees.py` → `_changed_row()` (109–124).

## Nhận xét cuối chặng

Từ 24 giờ số đo thô, dữ liệu đã đi qua sáu chặng để thành một con số có kèm độ tin cậy.

Điều nhóm rút ra: cách đơn giản khó bị đánh bại ở mốc gần, học chung ba chất không tốt hơn học riêng như nhóm nghĩ, và PM2.5 ở mốc xa vẫn là bài toán chưa giải xong.

---

# Câu hỏi phụ

Không đưa lên màn hình chính, để người trình bày chuẩn bị.

**Test có hoàn toàn mới với nhóm không?** Không hẳn. Nhóm không dùng Test để học hay chọn cấu hình, nhưng đã xem kết quả Test trong lúc phát triển. Vì vậy đây là kết quả thực nghiệm, chưa phải bài kiểm tra mù.

**Sang năm 2022 còn dùng được không?** Nhóm chấm lại các model năm 2021 trên bốn trạm còn đủ dữ liệu, từ 01/04 đến 21/06/2022. Sai số NO₂ và O₃ tăng ở mọi model và mọi mốc. PM2.5 không có xu hướng chung. Xem `docs/07_danh_gia_2022.md` trên `main`.

**Có model PM2.5 nào tốt hơn không?** Có một bản thử nghiệm đã vào `main`. Ở mốc 6 giờ nó giảm MAE từ 6,14 xuống 5,60, nhưng dự báo kém hơn ở những giờ ô nhiễm cao nhất, nên trang web vẫn dùng bản kết hợp. Xem `docs/06_pm25_issue6.md` trên `main`.

**Trạm nào đáng dè dặt nhất?** Trạm 1 chỉ có 93 mẫu Test, trong khi trạm 4 có 829.

**Vì sao trang web không huấn luyện model?** Huấn luyện chạy trước và lưu ra file. Trang chỉ đọc file, nên mọi lần mở đều ra cùng một kết quả.

# Việc còn để ngỏ

- Nút **Đặt lại** đưa về trạng thái nào: chưa chốt.
- Năm thanh điều kiện giả định và nút **Lưu kịch bản**: nội dung đang đặt ở mục 6.6, chưa chốt vị trí trên giao diện.
- Hình ở mục 5.2 và 5.4 là minh họa. Nếu muốn dùng trọng số hoặc cây thật thì cần lấy thêm từ model đã lưu.
