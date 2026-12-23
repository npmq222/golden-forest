# Transformer, TCN, GRU cho hướng giá và biến động (thử trên 2014–2016, kiểm một lần trên 2017–2019)

Code, báo cáo của agent và sổ ghi: [`research/hunt_2026-12-23/deep/`](../hunt_2026-12-23/deep/). Luật chấm commit ở `b1ac346`, trước khi mở 2017–2019, trong [`confirm_deep_2017_2019.py`](../../scripts/confirm_deep_2017_2019.py).
9 mã FX, vàng, chỉ số; quyết định mỗi 30 phút; đầu vào là 96 nến 15 phút. Mỗi mô hình một cấu hình, CPU. Không đọc giá 2020 trở đi.

## Kết luận

1. **Hướng giá: không dùng mạng chuỗi.** Transformer cho ic âm ở cả ba kỳ hạn trên 2017–2019. Không mô hình nào có lãi sau phí.
2. **Biến động: học máy hơn HAR, nhưng không cần mạng chuỗi.** LightGBM và GRU ngang nhau trên 2017–2019, đều giảm sai số khoảng 5% so với HAR từng mã.
3. Mạng biểu diễn được mẫu hình phi tuyến nhưng không tìm ra khi tín hiệu yếu như thật. Feature chọn kỹ và mô hình nhỏ hợp hơn.

## Hướng giá

ic (tương quan giữa dự báo và kết quả), trung bình 3 lần khởi tạo:

| Mô hình | 2014–16: 60 phút / 240 phút / 1 ngày | 2017–19: 60 phút / 240 phút / 1 ngày | Ròng 2017–19, bp mỗi lệnh |
|---|---|---|---|
| Ridge | +0,013 / +0,017 / +0,013 | +0,008 / +0,009 / +0,006 | -1,5 / -1,7 / -1,8 |
| MLP | +0,012 / +0,023 / +0,027 | +0,012 / +0,010 / -0,005 | -1,4 / -1,6 / -3,0 |
| Transformer | +0,011 / +0,016 / +0,012 | -0,006 / -0,008 / -0,012 | -1,7 / -2,1 / -3,3 |
| GRU | +0,012 / +0,017 / +0,018 | không chấm | |
| TCN | +0,006 / +0,008 / +0,009 | không chấm | |
| Transformer huấn luyện trước | +0,004 / +0,004 / +0,019 | không chấm | |

- Luật: ic hơn ridge quá 1,645 lần sai số và 10% tín hiệu mạnh nhất có lãi. Không mạng nào đạt. MLP hơn ridge nhiều nhất ở 60 phút: +0,004, sai số 0,004.
- 10% tín hiệu mạnh nhất cũng lỗ 1,0–4,9 bp ở mọi mô hình và kỳ hạn.

## Biến động 240 phút tới

| Mô hình | R² 2014–16 | R² 2017–19 | Sai số so với HAR từng mã, 2017–19 | t theo tuần |
|---|---|---|---|---|
| HAR từng mã, có khung giờ | 0,565 | 0,600 | mốc | |
| MLP | 0,593 | 0,618 | -4,5% | 4,4 |
| GRU | 0,606 | 0,619 | -4,7% | 4,7 |
| LightGBM | 0,589 | 0,621 | -5,2% | 4,9 |
| Trung bình GRU và LightGBM | 0,610 | 0,628 | -6,9% | 6,9 |

- GRU hơn LightGBM 4,3% trên 2014–2016 nhưng kém 0,5% trên 2017–2019, nên không đạt luật "cần mạng chuỗi" (hơn 2%, t từ 2). Dữ liệu huấn luyện nhiều hơn có thể là lý do, chưa kiểm.
- Trung bình hai mô hình hơn LightGBM 1,9% (t 6,2), chưa có chỗ dùng đủ lớn để đổi lấy độ phức tạp.
- Dự báo biến động không cho hướng. Dùng để chỉnh khối lượng đã thử và không áp dụng ([báo cáo](explore_vol_sizing_2015_2019.md)). Chỗ còn lại: lọc theo spread so với biến động, dừng lỗ, chuẩn hoá nhãn.

## Dò tín hiệu cài sẵn (kiểm 2016)

Tương quan giữa dự báo và tín hiệu đã cài, ic 0,05: tuyến tính thì ridge 0,77, MLP 0,57, GRU 0,58, transformer 0,30; mẫu hình chuỗi thì ridge 0,13, các mạng 0,02–0,05.
Ở ic 0,50 GRU đạt 0,61 và transformer 0,47, ridge 0,20: mạng học được khi tín hiệu đủ mạnh.

## Giới hạn

Một cấu hình nhỏ mỗi mô hình, 9 mã, 2–8 năm huấn luyện. Chưa đo giữ 2–5 ngày, dữ liệu tick, hay hàng trăm mã; ở quy mô đó kết luận có thể khác.
