# Đánh giá mở rộng theo thời gian 2022 và kiểm chứng RF mới cho PM2.5

Phụ trách: Hoàng Anh (TV3), [Issue #10](https://github.com/quanpt090706/airguard-hcmc/issues/10). MAE và RMSE tính bằng µg/m³.

## Kết luận

1. **Dùng lại mô hình 2021 cho 2022:** MAE của NO₂ và O₃ tăng ở cả 10 phương pháp và cả ba mốc. PM2.5 không có xu hướng chung: MAE đổi từ −15% đến +11% tùy mô hình và mốc.
2. **RF mới, +6h:** MAE, RMSE và R² đều tốt hơn RF kết hợp ở cả hai kỳ. R² năm 2022 là 0,272 so với 0,050.
3. **RF mới, +24h:** RMSE và R² tốt hơn ở cả hai kỳ. Mức giảm MAE chưa chắc chắn, và RF mới **không hơn nền 24 giờ không dùng RF**.
4. **Giờ ô nhiễm cao:** RF mới **không** dự báo tốt hơn RF kết hợp ở mốc nào, kỳ nào. Ở +24h, sai số nhóm cao tăng rõ trong cả hai kỳ và mọi giờ cao đều bị dự báo thấp.

**Đề xuất để nhóm quyết định:** ở **+6h**, thay bằng RF mới nếu dashboard ghi rõ giới hạn khi ô nhiễm cao. Ở **+24h**, giữ RF kết hợp. Không dùng phương án nào ở đây làm cảnh báo đỉnh: RF kết hợp cũng dự báo thấp hơn thực tế ở 94–99% số giờ cao.

## Cách chấm

- Cùng bốn trạm 2, 3, 4, 6: 2.986 mẫu kỳ 01/06–27/07/2021 và 4.711 mẫu kỳ 01/04–21/06/2022. Mỗi phương pháp có 26.874 và 42.399 dự báo.
- Chỉ suy luận bằng mô hình, bộ chuẩn hóa, trọng số phối hợp và độ rộng khoảng đã lưu. Linear được chặn tại 0 khi chấm, file gốc giữ nguyên.
- Mã RF mới lấy từ [PR #8](https://github.com/quanpt090706/airguard-hcmc/pull/8), commit `29ee5d1d319177fb67acc5602eaadaa8eba4100f`. Hai file `.joblib` không có trong Git nên được dựng lại bằng lệnh của Long.
- Trước khi chấm, chương trình kiểm tra dự báo Test 2021 trên cả sáu trạm. Từng file phải có đủ mô hình dự kiến và mỗi mô hình phải có đúng một dự báo cho mỗi khóa gồm trạm, giờ phát, chất, mốc và tập dữ liệu. Nhãn phải khớp dữ liệu gốc trong phạm vi 10⁻⁹. Dự báo phải hữu hạn và khớp từng dòng với kết quả lưu cục bộ trong phạm vi 10⁻⁶ µg/m³.
- Với PM2.5, chương trình còn so sánh số mẫu, MAE, RMSE và R² với bảng Test đã công bố trong PR #8. Các ngưỡng đối chiếu được mô tả ở [phần tái lập](#tái-lập).
- Dòng gộp tính từ từng dự báo, không lấy trung bình R² các trạm.

## 1. Mười phương pháp, 2021 → 2022

**MAE gộp bốn trạm**

| Mô hình | PM2.5 1h | PM2.5 6h | PM2.5 24h | NO₂ 1h | NO₂ 6h | NO₂ 24h | O₃ 1h | O₃ 6h | O₃ 24h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF chung | 3,70 → 3,96 | 7,19 → 6,45 | 7,91 → 7,03 | 9,54 → 12,17 | 13,71 → 18,74 | 13,75 → 16,97 | 10,09 → 12,27 | 17,03 → 18,96 | 16,55 → 20,13 |
| RF riêng | 3,19 → 3,31 | 6,16 → 6,46 | 8,02 → 6,83 | 8,24 → 10,49 | 12,72 → 19,73 | 14,11 → 17,80 | 9,66 → 11,43 | 17,05 → 18,64 | 16,92 → 19,73 |
| RF kết hợp | 3,16 → 3,12 | 6,39 → 6,44 | 6,21 → 6,67 | 8,20 → 10,18 | 12,35 → 17,80 | 13,55 → 16,54 | 9,51 → 11,31 | 15,29 → 17,79 | 15,79 → 19,49 |
| Cây quyết định | 3,93 → 4,26 | 7,65 → 7,11 | 8,36 → 7,60 | 12,09 → 17,58 | 16,45 → 24,39 | 15,51 → 21,50 | 12,34 → 14,28 | 20,44 → 22,24 | 19,47 → 22,29 |
| SVR | 3,84 → 3,91 | 5,86 → 5,96 | 5,66 → 6,30 | 10,29 → 13,05 | 15,14 → 20,07 | 13,66 → 17,94 | 11,92 → 13,31 | 16,51 → 18,76 | 15,60 → 19,67 |
| Ridge | 3,34 → 3,13 | 7,12 → 6,22 | 6,77 → 6,43 | 8,49 → 10,38 | 15,21 → 18,85 | 13,19 → 16,06 | 9,87 → 11,56 | 17,75 → 19,41 | 15,89 → 19,61 |
| Lasso | 3,22 → 3,11 | 7,14 → 6,22 | 6,34 → 6,41 | 8,46 → 10,08 | 15,24 → 17,59 | 13,53 → 16,27 | 9,88 → 11,30 | 17,18 → 19,35 | 15,62 → 19,34 |
| Linear | 3,36 → 3,15 | 7,25 → 6,27 | 6,76 → 6,46 | 8,53 → 10,33 | 15,42 → 17,66 | 13,71 → 16,76 | 9,86 → 11,59 | 17,53 → 19,44 | 16,64 → 20,41 |
| Same-hour | 6,74 → 6,90 | 6,47 → 6,90 | 6,43 → 7,12 | 14,97 → 17,62 | 14,74 → 17,60 | 14,60 → 17,67 | 17,42 → 21,63 | 17,07 → 21,33 | 17,42 → 21,79 |
| Persistence | 3,20 → 3,15 | 7,19 → 7,25 | 6,43 → 7,12 | 9,91 → 11,49 | 32,11 → 32,33 | 14,60 → 17,67 | 10,99 → 12,60 | 28,23 → 30,40 | 17,42 → 21,79 |

**RMSE gộp bốn trạm**

| Mô hình | PM2.5 1h | PM2.5 6h | PM2.5 24h | NO₂ 1h | NO₂ 6h | NO₂ 24h | O₃ 1h | O₃ 6h | O₃ 24h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF chung | 6,22 → 6,32 | 9,98 → 9,07 | 10,19 → 9,94 | 13,58 → 16,80 | 18,43 → 25,51 | 19,07 → 23,17 | 14,79 → 18,65 | 24,08 → 26,73 | 22,81 → 28,65 |
| RF riêng | 5,95 → 5,92 | 9,35 → 9,35 | 10,38 → 9,85 | 12,37 → 15,15 | 17,51 → 26,85 | 19,78 → 24,13 | 14,67 → 17,78 | 24,12 → 26,02 | 22,96 → 28,03 |
| RF kết hợp | 6,76 → 7,30 | 10,07 → 9,92 | 10,18 → 11,14 | 12,30 → 14,74 | 17,22 → 24,47 | 19,16 → 22,91 | 14,48 → 17,51 | 21,78 → 25,21 | 22,40 → 28,02 |
| Cây quyết định | 6,46 → 6,71 | 10,96 → 10,09 | 11,53 → 10,86 | 16,74 → 23,12 | 22,18 → 32,22 | 21,42 → 28,22 | 17,44 → 21,23 | 29,13 → 31,07 | 26,57 → 31,92 |
| SVR | 6,52 → 6,52 | 9,16 → 9,00 | 8,76 → 9,69 | 14,38 → 18,50 | 20,47 → 26,82 | 18,79 → 24,89 | 16,97 → 19,73 | 22,65 → 26,93 | 21,61 → 28,84 |
| Ridge | 6,67 → 7,12 | 10,17 → 9,22 | 9,29 → 9,70 | 12,65 → 14,92 | 19,88 → 25,22 | 18,59 → 22,26 | 14,68 → 17,64 | 23,84 → 27,03 | 22,06 → 27,89 |
| Lasso | 6,57 → 7,07 | 10,17 → 9,23 | 8,97 → 9,70 | 12,64 → 14,61 | 20,03 → 23,67 | 19,15 → 22,62 | 14,79 → 17,49 | 23,38 → 27,06 | 21,77 → 27,79 |
| Linear | 6,72 → 7,17 | 10,31 → 9,29 | 9,35 → 9,86 | 12,70 → 14,88 | 20,19 → 23,80 | 19,11 → 23,11 | 14,65 → 17,69 | 23,61 → 27,05 | 22,88 → 28,50 |
| Same-hour | 11,40 → 11,41 | 11,10 → 11,46 | 11,02 → 12,13 | 22,35 → 24,81 | 21,83 → 24,82 | 21,58 → 24,92 | 25,09 → 31,18 | 24,65 → 30,50 | 24,99 → 31,56 |
| Persistence | 6,94 → 7,58 | 11,91 → 12,02 | 11,02 → 12,13 | 15,24 → 17,04 | 41,47 → 41,21 | 21,58 → 24,92 | 16,97 → 19,54 | 37,91 → 40,23 | 24,99 → 31,56 |

**R² gộp bốn trạm**

| Mô hình | PM2.5 1h | PM2.5 6h | PM2.5 24h | NO₂ 1h | NO₂ 6h | NO₂ 24h | O₃ 1h | O₃ 6h | O₃ 24h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF chung | 0,57 → 0,61 | −0,15 → 0,21 | −0,26 → 0,12 | 0,83 → 0,80 | 0,68 → 0,55 | 0,66 → 0,63 | 0,70 → 0,68 | 0,20 → 0,34 | 0,30 → 0,29 |
| RF riêng | 0,61 → 0,65 | −0,01 → 0,16 | −0,31 → 0,14 | 0,86 → 0,84 | 0,71 → 0,50 | 0,64 → 0,60 | 0,71 → 0,71 | 0,20 → 0,37 | 0,29 → 0,32 |
| RF kết hợp | 0,49 → 0,47 | −0,17 → 0,05 | −0,26 → −0,10 | 0,86 → 0,85 | 0,72 → 0,59 | 0,66 → 0,64 | 0,71 → 0,72 | 0,35 → 0,41 | 0,33 → 0,32 |
| Cây quyết định | 0,54 → 0,56 | −0,39 → 0,02 | −0,62 → −0,05 | 0,74 → 0,63 | 0,54 → 0,28 | 0,57 → 0,45 | 0,58 → 0,59 | −0,16 → 0,10 | 0,05 → 0,12 |
| SVR | 0,53 → 0,58 | 0,03 → 0,22 | 0,06 → 0,17 | 0,81 → 0,76 | 0,61 → 0,50 | 0,67 → 0,58 | 0,61 → 0,64 | 0,30 → 0,33 | 0,37 → 0,28 |
| Ridge | 0,51 → 0,50 | −0,19 → 0,18 | −0,05 → 0,16 | 0,85 → 0,84 | 0,63 → 0,56 | 0,68 → 0,66 | 0,71 → 0,72 | 0,22 → 0,32 | 0,35 → 0,33 |
| Lasso | 0,52 → 0,51 | −0,19 → 0,18 | 0,02 → 0,16 | 0,85 → 0,85 | 0,63 → 0,61 | 0,66 → 0,65 | 0,70 → 0,72 | 0,25 → 0,32 | 0,36 → 0,33 |
| Linear | 0,50 → 0,49 | −0,23 → 0,17 | −0,07 → 0,14 | 0,85 → 0,85 | 0,62 → 0,61 | 0,66 → 0,63 | 0,71 → 0,71 | 0,24 → 0,32 | 0,30 → 0,30 |
| Same-hour | −0,45 → −0,28 | −0,42 → −0,27 | −0,48 → −0,31 | 0,54 → 0,57 | 0,56 → 0,57 | 0,57 → 0,57 | 0,14 → 0,11 | 0,17 → 0,14 | 0,16 → 0,14 |
| Persistence | 0,46 → 0,43 | −0,64 → −0,40 | −0,48 → −0,31 | 0,79 → 0,80 | −0,60 → −0,17 | 0,57 → 0,57 | 0,61 → 0,65 | −0,97 → −0,50 | 0,16 → 0,14 |

**Tỷ lệ phủ thực tế của khoảng 80% (%)**

| Mô hình | PM2.5 1h | PM2.5 6h | PM2.5 24h | NO₂ 1h | NO₂ 6h | NO₂ 24h | O₃ 1h | O₃ 6h | O₃ 24h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF chung | 89 → 85 | 86 → 89 | 85 → 89 | 89 → 82 | 88 → 78 | 88 → 82 | 84 → 80 | 80 → 79 | 82 → 79 |
| RF riêng | 87 → 86 | 88 → 87 | 85 → 89 | 88 → 83 | 88 → 73 | 88 → 82 | 83 → 80 | 81 → 79 | 82 → 80 |
| RF kết hợp | 85 → 86 | 87 → 86 | 92 → 90 | 89 → 84 | 89 → 77 | 88 → 82 | 84 → 81 | 84 → 81 | 84 → 78 |
| Cây quyết định | 89 → 86 | 85 → 88 | 83 → 87 | 88 → 75 | 88 → 76 | 88 → 79 | 83 → 80 | 85 → 83 | 79 → 77 |
| SVR | 87 → 85 | 88 → 86 | 92 → 88 | 89 → 83 | 91 → 81 | 91 → 84 | 81 → 79 | 83 → 80 | 85 → 80 |
| Ridge | 87 → 87 | 84 → 88 | 93 → 90 | 89 → 84 | 90 → 83 | 90 → 85 | 84 → 80 | 82 → 80 | 85 → 81 |
| Lasso | 86 → 87 | 84 → 88 | 93 → 90 | 90 → 85 | 91 → 86 | 89 → 85 | 84 → 80 | 83 → 79 | 85 → 81 |
| Linear | 86 → 87 | 84 → 88 | 92 → 90 | 89 → 84 | 91 → 86 | 90 → 84 | 84 → 80 | 82 → 79 | 84 → 80 |
| Same-hour | 92 → 92 | 92 → 90 | 92 → 90 | 90 → 86 | 90 → 87 | 89 → 85 | 87 → 81 | 87 → 81 | 86 → 80 |
| Persistence | 85 → 86 | 87 → 87 | 92 → 90 | 87 → 84 | 86 → 87 | 89 → 85 | 83 → 80 | 80 → 79 | 86 → 80 |

**Thay đổi rõ nhất**

- **Xấu nhất: NO₂ +6h ở trạm 6.** MAE của RF riêng tăng từ 12,96 lên 28,46 (+120%), RF chung +96%, RF kết hợp +94%. Persistence gần như không đổi ở dòng gộp. NO₂ trung bình của trạm này tăng từ khoảng 92 lên 126 µg/m³.
- **Khoảng dự báo NO₂ +6h không còn đủ rộng.** Độ phủ của RF kết hợp giảm từ 88,9% xuống 77,2%, RF riêng từ 88,0% xuống 73,0%.
- **Tốt lên nhiều nhất: PM2.5 ở trạm 3.** MAE của RF kết hợp giảm 17–23% ở ba mốc. PM2.5 trung bình tại đây giảm từ 20,8 xuống 16,2. Ngược lại, trạm 6 tăng 36–46%. Hai chiều này bù nhau nên dòng gộp của RF kết hợp chỉ đổi từ −1% đến +7%.
- **Tỷ trọng trạm không giải thích được mức tăng.** Tính MAE 2022 theo tỷ trọng mẫu 2021 chỉ làm kết quả lệch vài phần trăm (cột `mae_2022_at_2021_mix`).
- **R² tăng không đồng nghĩa sai số giảm.** NO₂ và O₃ năm 2022 dao động mạnh hơn, nên có trường hợp R² tăng trong khi MAE và RMSE cũng tăng, ví dụ O₃ +6h của RF kết hợp.
- **Thứ hạng thay đổi.** RF kết hợp có MAE thấp nhất ở 5/9 cặp năm 2021 nhưng chỉ 1/9 năm 2022; Lasso đứng đầu 5/9 trong năm 2022.

Hai kỳ khác cả năm lẫn mùa (tháng 6–7 so với tháng 4–6), nên chưa tách được phần do mô hình cũ đi và phần do mùa.

## 2. RF mới cho PM2.5

Nhóm cao gồm các giờ có nhãn từ phân vị 95% trở lên, lấy riêng theo kỳ và mốc trên bốn trạm gộp. Cả bốn phương án chấm trên cùng mẫu. Đây là phân tích sau dự báo.

| Mốc | Kỳ | Ngưỡng (µg/m³) | Số mẫu | Trạm 2 / 3 / 4 / 6 |
| --- | --- | ---: | ---: | --- |
| +6h | 2021 | 34,55 | 150 | 16 / 64 / 59 / 11 |
| +6h | 2022 | 38,15 | 236 | 37 / 24 / 142 / 33 |
| +24h | 2021 | 33,37 | 150 | 20 / 69 / 53 / 8 |
| +24h | 2022 | 39,22 | 236 | 35 / 33 / 139 / 29 |

### +6 giờ

| Phương án | Kỳ | MAE | RMSE | R² | MAE nhóm cao | Dự báo thấp hơn thực tế | Phủ khoảng 80% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF kết hợp hiện tại | 2021 | 6,386 | 10,074 | −0,171 | 24,684 | 148/150 | 86,6% |
| **RF mới (#8)** | 2021 | 5,789 | 9,315 | −0,001 | 27,292 | 150/150 | 86,4% |
| Nền 24 giờ, không RF | 2021 | 6,124 | 9,597 | −0,063 | 27,027 | 150/150 | – |
| Đối chứng 28 ngày † | 2021 | 5,164 | 8,610 | 0,145 | 27,107 | 150/150 | – |
| RF kết hợp hiện tại | 2022 | 6,441 | 9,918 | 0,050 | 21,120 | 221/236 | 86,4% |
| **RF mới (#8)** | 2022 | 5,437 | 8,686 | 0,272 | 21,908 | 227/236 | 87,4% |
| Nền 24 giờ, không RF | 2022 | 5,717 | 8,936 | 0,229 | 21,188 | 215/236 | – |
| Đối chứng 28 ngày † | 2022 | 6,032 | 9,262 | 0,172 | 25,696 | 236/236 | – |

### +24 giờ

| Phương án | Kỳ | MAE | RMSE | R² | MAE nhóm cao | Dự báo thấp hơn thực tế | Phủ khoảng 80% |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF kết hợp hiện tại | 2021 | 6,210 | 10,180 | −0,263 | 22,039 | 143/150 | 91,9% |
| **RF mới (#8)** | 2021 | 6,125 | 8,878 | 0,040 | 24,426 | 150/150 | 90,9% |
| Nền 24 giờ, không RF | 2021 | 5,410 | 8,522 | 0,115 | 24,770 | 150/150 | – |
| Đối chứng 28 ngày † | 2021 | 5,051 | 8,331 | 0,154 | 25,509 | 150/150 | – |
| RF kết hợp hiện tại | 2022 | 6,674 | 11,136 | −0,101 | 23,248 | 224/236 | 90,0% |
| **RF mới (#8)** | 2022 | 6,271 | 9,729 | 0,160 | 27,554 | 236/236 | 87,9% |
| Nền 24 giờ, không RF | 2022 | 6,252 | 9,679 | 0,168 | 26,232 | 236/236 | – |
| Đối chứng 28 ngày † | 2022 | 6,457 | 9,899 | 0,130 | 28,185 | 236/236 | – |

† Đối chứng 28 ngày cần lịch sử 28 ngày, dài hơn 24 giờ của các phương án còn lại, nên không cùng điều kiện đầu vào.

**RF mới so với RF kết hợp.** Số dương là RF mới tốt hơn. Trong ngoặc là khoảng 95% khi lấy lại mẫu theo ngày phát 2.000 lần.

| Mốc | Kỳ | Giảm MAE | Giảm RMSE | Giảm MAE nhóm cao |
| --- | --- | ---: | ---: | ---: |
| +6h | 2021 | +0,60 [0,31; 0,89] | +0,76 [0,23; 1,24] | −2,61 [−3,94; −1,05] |
| +6h | 2022 | +1,00 [0,77; 1,24] | +1,23 [0,81; 1,73] | −0,79 [−1,87; 0,25] |
| +24h | 2021 | +0,09 [−0,40; 0,60] | +1,30 [0,49; 2,26] | −2,39 [−3,67; −0,75] |
| +24h | 2022 | +0,40 [−0,02; 0,81] | +1,41 [0,40; 2,53] | −4,31 [−6,11; −2,54] |

| Tiêu chí | +6h | +24h |
| --- | --- | --- |
| R² | Tốt hơn ở cả hai kỳ | Tốt hơn ở cả hai kỳ |
| RMSE | Tốt hơn ở cả hai kỳ | Tốt hơn ở cả hai kỳ |
| MAE toàn kỳ | Tốt hơn ở cả hai kỳ | Giảm nhẹ, khoảng 95% chứa 0 ở cả hai kỳ |
| MAE nhóm cao | Kém hơn rõ năm 2021; năm 2022 kém hơn 0,79 nhưng khoảng 95% chứa 0 | Kém hơn rõ ở cả hai kỳ, năm 2022 là 4,31 |
| So với nền 24 giờ | MAE, RMSE tốt hơn ở cả hai kỳ | Kém hơn năm 2021, ngang nhau năm 2022 |

**Kết quả gộp tốt lên nhưng rủi ro bỏ sót đỉnh tăng.** Ở +24h năm 2022, RF mới dự báo thấp hơn thực tế ở cả 236/236 giờ cao, trung bình thấp hơn 27,6 µg/m³; RF kết hợp thấp hơn 22,8. Trạm 4 chiếm 60% nhóm cao năm 2022, nên con số này chủ yếu nói về trạm 4.

**Từng trạm, RF kết hợp → RF mới, +6h**

| Trạm | MAE 2021 | RMSE 2021 | R² 2021 | MAE 2022 | RMSE 2022 | R² 2022 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5,13 → 4,69 | 6,98 → 6,51 | −0,19 → −0,04 | 5,58 → 4,60 | 8,07 → 7,03 | −0,11 → 0,16 |
| 3 | 9,07 → 8,54 | 12,32 → 11,64 | −0,42 → −0,27 | 7,44 → 6,23 | 10,16 → 9,15 | −0,20 → 0,03 |
| 4 | 7,38 → 6,38 | 13,01 → 11,79 | −0,20 → 0,02 | 7,71 → 6,65 | 10,97 → 9,81 | 0,13 → 0,31 |
| 6 | 4,14 → 3,78 | 5,82 → 5,43 | −0,15 → 0,00 | 5,62 → 4,76 | 10,50 → 8,89 | −0,24 → 0,11 |

**Từng trạm, RF kết hợp → RF mới, +24h**

| Trạm | MAE 2021 | RMSE 2021 | R² 2021 | MAE 2022 | RMSE 2022 | R² 2022 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4,57 → 4,57 | 6,40 → 6,10 | −0,04 → 0,05 | 5,44 → 5,19 | 8,26 → 7,67 | −0,11 → 0,05 |
| 3 | 8,28 → 7,68 | 11,86 → 10,24 | −0,30 → 0,03 | 6,90 → 6,87 | 10,35 → 9,77 | −0,03 → 0,08 |
| 4 | 7,76 → 7,16 | 13,85 → 11,48 | −0,48 → −0,02 | 8,75 → 8,24 | 12,93 → 12,18 | −0,08 → 0,04 |
| 6 | 4,27 → 5,13 | 5,94 → 6,17 | −0,37 → −0,48 | 6,04 → 5,33 | 12,43 → 9,23 | −0,71 → 0,06 |

Ở +24h, trạm 6 năm 2021 là trường hợp ngược chiều rõ: MAE tăng từ 4,27 lên 5,13.

SVR đang có sẵn cũng đáng so ở +24h: MAE/RMSE là 5,66/8,76 năm 2021 và 6,30/9,69 năm 2022, tốt hơn RF mới ở kỳ đầu và ngang ở kỳ sau.

Đối chứng 28 ngày tốt nhất trên Test 2021 nhưng năm 2022 kém RF mới ở +6h. Kết quả này ủng hộ việc #8 không chọn lại theo Test.

## Giới hạn

- Đây là **đánh giá mở rộng theo thời gian, không phải kiểm tra mù**. Nhóm đã xem một phần kết quả 2022 trong [thí nghiệm loại nhóm đặc trưng](05_ablation.md), và Test 2021 đã được xem khi phát triển.
- Chỉ có bốn trạm và mỗi kỳ chưa tới ba tháng. Không suy rộng cho trạm 1, 5 hay mùa khác.
- Khoảng 95% lấy lại mẫu theo ngày, chưa xử lý phụ thuộc giữa các ngày liền nhau nên có thể hẹp hơn thực tế.
- Lúc 10h ngày 02/05/2022, trạm 6 ghi 229,9 µg/m³ trong khi giờ trước và sau là 7,7 và 11,2. Giữ nguyên nhãn theo quy tắc chung. Khi thử bỏ các mẫu trạm 6 có giờ phát hoặc giờ đích trong ngày này, RMSE của RF mới và RF kết hợp là 8,10 và 9,27 ở +6h, 9,26 và 10,39 ở +24h, nên kết luận không đổi.

## Tái lập

Cần dữ liệu và mô hình từ [mục 2.6](02_kien_truc_va_du_lieu.md#26-tạo-kết-quả-cho-dashboard). Chạy từ gốc repo:

```bash
python -m airguard.models.linear_baseline --test
python -m airguard.features.temporal
python -m airguard.models.experiment_pm25
python -m airguard.evaluation.temporal
python -m pytest -q tests/test_temporal_evaluation.py
```

Lệnh `experiment_pm25` ghi kết quả lần chạy vào `data/processed/issue6_reports/` và dự báo từng dòng vào `data/processed/issue6_test_predictions.parquet`. Hai file đối chứng `reports/issue6_test.csv` và `reports/issue6_config.json` phải giữ nguyên như trong PR #8. Nếu từng chạy phiên bản cũ, dùng `git diff 29ee5d1 -- reports/issue6_test.csv reports/issue6_config.json` để kiểm tra thay đổi trước khi đối chiếu.

Khi huấn luyện lại RF trên máy khác, MAE ở +6h trong một lần chạy là 5,603723 µg/m³ so với 5,602737 µg/m³ trong bảng gốc. Sai lệch tuyệt đối lớn nhất quan sát được qua hai mốc trong lần chạy này là 0,000986 với MAE, 0,000631 với RMSE và 0,000137 với R².

- Nếu bất kỳ chỉ số RF nào lệch quá 10⁻⁶, chương trình báo độ lệch. Chương trình dừng nếu MAE hoặc RMSE lệch quá 0,002 µg/m³ hoặc R² lệch quá 0,0005. Đây là ngưỡng kỹ thuật của dự án dựa trên lần chạy lại, không phải tiêu chí đánh giá chất lượng mô hình.
- Hai đối chứng nền 24 giờ và lịch sử 28 ngày vẫn dùng giới hạn 10⁻⁶ cho từng chỉ số. Khi vượt giới hạn, kiểm tra phiên bản thư viện, dữ liệu và cấu hình đã chọn trước khi chấm lại.

| File trong `reports/temporal/` | Nội dung |
| --- | --- |
| `metrics.csv` | Điểm 10 phương pháp theo kỳ, chất, mốc, trạm; trạm 0 là gộp bốn trạm |
| `changes.csv` | Chênh lệch 2022 so với 2021 |
| `pm25_metrics.csv`, `pm25_changes.csv` | Bốn phương án PM2.5 ở +6h, +24h |
| `pm25_high.csv` | Ngưỡng, số mẫu, MAE và số lần dự báo thấp ở nhóm cao |
| `pm25_uncertainty.csv` | Khoảng 95% của mức cải thiện |
| `manifest.json` | Commit #8, phiên bản scikit-learn, mã băm SHA-256 của các mô hình |

Dashboard, mô hình và `reports/metrics.csv` sáu trạm không thay đổi.
