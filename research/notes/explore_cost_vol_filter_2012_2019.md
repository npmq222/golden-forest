# Chỉ vào lệnh khi phí rẻ so với biến động (Dev đến 2019)

Script [`explore_cost_vol_filter_2012_2019.py`](../../scripts/explore_cost_vol_filter_2012_2019.py). Luật commit trước khi xem lãi lỗ (`86f1653`), chạy lại sau một lỗi (`cf08413`). Không đọc giá 2020+, không ghi trial.

## Kết luận

1. **Không áp dụng, đóng hướng này.** Lọc làm FX2 và Gotobi kém đi, và không cứu được tín hiệu đảo chiều 30 phút.
2. **Với FX2 và Gotobi, "phí rẻ" thực ra là "biến động cao"**: tương quan hạng của tỷ số với biến động dự báo là -0,94 và -0,96, vì spread hầu như không đổi.
3. **Tín hiệu đảo chiều không thể giao dịch bằng lệnh thị trường**: ở nhóm rẻ nhất, lãi gộp 0,27 điểm cơ bản, phí 1,15. Riêng hoa hồng hai chiều (0,50) đã lớn hơn lãi gộp, nên bỏ hẳn spread vẫn lỗ.

## Bộ lọc

Tỷ số = (trung vị spread 30 phút qua + hoa hồng hai chiều) / biến động dự báo của thời gian giữ lệnh. Giữ lệnh khi tỷ số dưới phân vị 1/3 của 250 ngày trước. Một cấu hình cho mỗi nhánh.
Đạt khi hơn 90% của 1.000 tập con ngẫu nhiên cùng số lệnh, ở cả hai nửa giai đoạn. FX2, Gotobi phải thêm được 0,05 Sharpe cho danh mục 4 nhánh; đảo chiều phải có lãi ròng dương.

## Kết quả

| Nhánh, giai đoạn | Lệnh giữ / tổng | Tất cả | Giữ lại | Mốc 90% ngẫu nhiên | p |
|---|---|---|---|---|---|
| FX2 2017-01 → 2018-06, Sharpe | 24 / 147 | +1,74 | +0,45 | +1,56 | 0,58 |
| FX2 2018-07 → 2019-12, Sharpe | 24 / 133 | +0,93 | +0,59 | +1,41 | 0,40 |
| Gotobi 2015-01 → 2017-06, Sharpe | 62 / 161 | +0,91 | +0,27 | +1,14 | 0,70 |
| Gotobi 2017-07 → 2019-12, Sharpe | 34 / 164 | +0,89 | +0,20 | +1,11 | 0,65 |
| Đảo chiều 2012 → 2015, bp ròng mỗi lệnh | 62.191 / 171.039 | -1,27 | -0,91 | -1,22 | 0,001 |
| Đảo chiều 2016 → 2019, bp ròng mỗi lệnh | 52.870 / 176.811 | -1,15 | -0,85 | -1,10 | 0,001 |

- Danh mục 4 nhánh 2017–2019: lọc FX2 làm Sharpe giảm 0,32, lọc Gotobi giảm 0,41 (trung bình InvVol và EW).
- Đảo chiều hơn tập ngẫu nhiên chủ yếu vì phí thấp hơn: lãi gộp của lệnh giữ là +0,35 và +0,18, của mọi lệnh là +0,21 và +0,18. Lỗ sau phí ở cả 8 năm và cả 9 cặp.

## Giới hạn

- 2017 biến động thấp nên FX2 và Gotobi còn rất ít lệnh: phép thử hai nhánh này yếu, chỉ đủ nói "không có bằng chứng lọc giúp ích".
- Roadmap dẫn kết quả Canopy (2,06 → 3,09). Đó là lọc theo **khối lượng giao dịch** và chọn sau khi đã xem, không phải theo spread/biến động; ở đây chỉ là phép tương tự.

## Đã kiểm

- Tính lại bộ lọc bằng mã riêng, từng quyết định. Lần đầu lệch 23/325 lệnh Gotobi: giờ Tokyo bị tách làm hai nhóm vì giờ mùa hè New York. Đã sửa, chạy lại; giờ khớp 100% cả ba nhánh, kết luận không đổi.
  Sổ Dev giữ cả hai dòng.
- Cắt bỏ dữ liệu tương lai không làm đổi quyết định nào trước đó. Chạy thử trên lãi lỗ xáo trộn: không nhánh nào đạt.
- Test: 118/118 qua.
