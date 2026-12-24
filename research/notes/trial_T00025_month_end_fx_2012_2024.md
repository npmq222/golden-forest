# FX cuối tháng theo S&P 500: đóng (`T00025`, 2026-12-24)

**Kết luận: đạt đến 2019 nhưng lỗ trên 2020–2024, nên không dùng.**

- Cơ chế (Melvin và Prins 2015): cổ phiếu Mỹ tăng trong tháng thì người giữ ở nước ngoài phải bán thêm đô để phòng hộ, dồn vào 16:00 London ngày làm việc cuối tháng.
- Luật: S&P tăng từ đầu tháng thì bán đô với 7 cặp, giảm thì mua; vào 16:00 London ngày áp chót, ra 16:00 London ngày cuối. Commit ở `9238a32` trước khi chạy.
- Script: [`explore_month_end_fx_2012_2024.py`](../../scripts/explore_month_end_fx_2012_2024.py).

| Lãi ròng trung bình mỗi tháng, bp | 2012–2019 (89 tháng) | 2020–2024 (59 tháng) |
|---|---|---|
| **Luật chính** | **+8,1** (p 0,012; Sharpe +0,71) | **-6,2** (p 0,83; Sharpe -0,62) |
| Cùng luật, ngày thứ 3 đến 12 tính từ cuối tháng | -3,1 | +0,6 |
| Luôn bán đô ngày cuối tháng | +6,5 | -2,3 |
| 08:00 đến 16:00 London ngày cuối | +6,9 | -3,7 |
| Đánh ngược từ 16:00 ngày cuối sang hôm sau | +10,4 | -4,0 |
| Chia khối lượng theo mức tăng của S&P | +14,6 | -1,9 |

- Theo năm: 5/8 năm dương đến 2019; sau đó 2020 `+10,5`, 2021 `-23,9`, 2022 `-17,3`, 2023 `-3,4`, 2024 `+3,8`.
- Phần lớn lãi đến 2019 có cả ở "luôn bán đô", nên tín hiệu S&P thêm ít.
- Tính lại bằng mã riêng: `+8,48` (84 tháng có đủ giá theo mã đó) và `-6,24` (59 tháng).

**Bài học chung:** đây là ý thứ ba liên tiếp (sau nhánh lịch chỉ số và khoảng lệch CPI) có p nhỏ trên Dev rồi hỏng trên 2020–2024.
Từ nay một ý phải giữ dấu ở cả hai giai đoạn mới được xem tiếp; p nhỏ trên Dev một mình không đủ.
