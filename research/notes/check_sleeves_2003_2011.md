# Ba nhánh trên 2003–2011, độ trễ của Gotobi, và danh mục khi bỏ PRE_CPI (`T00033`, 2026-12-25)

**Kết luận**

1. **Gotobi là hiệu ứng thật rõ nhất của dự án:** 9/9 năm chưa từng xem đều dương, +4,8 bp mỗi lệnh, `p` < 0,001. Lợi thế nhỏ dần theo thời gian.
2. **PRE_CPI không giữ được:** 2003–2011 lỗ 3,0 bp mỗi lệnh, lãi trước phí không hơn ngày thường. Cộng với 2012–2014 lỗ, nhánh này chỉ có lãi từ 2015.
3. **Trước FOMC (vàng + EUR) chưa kết luận được:** +3,1 bp, `p` 0,30, bỏ 3 lệnh tốt nhất thì âm.
4. Bỏ PRE_CPI thì danh mục 2020–2024 còn InvVol `+1,52`, EW `+1,27` (đang là `+1,71`, `+1,50`). **Chưa đổi danh mục, chờ Quang quyết.**

Cách đọc commit trước khi chạy (`bce7e7f`), chạy một lần. Không đọc giá từ 2025.

## 2003–2011

"Giữ được": lãi ròng > 0 và `p` < 0,10. "Hỏng": lãi trước phí không hơn ngày thường.

| Nhánh | Lệnh | Trước phí (ngày thường), bp | Ròng, bp | `p` | Bỏ 3 lệnh tốt nhất | Sharpe | |
|---|---:|---:|---:|---:|---:|---:|---|
| Gotobi, USDJPY | 589 | +6,6 (+2,4) | **+4,8** | <0,001 | +4,1 | +1,35 | giữ được |
| Gotobi, EURJPY | 591 | +3,6 (-0,3) | +1,7 | 0,002 | +0,7 | +0,29 | giữ được, mỏng |
| PRE_CPI, vàng | 98 | +5,5 (+5,7) | -3,0 | 0,576 | -10,1 | -0,18 | hỏng |
| Trước FOMC, vàng + EUR | 58 | +8,8 (+2,9) | +3,1 | 0,300 | -3,6 | +0,17 | chưa rõ |

Gotobi theo cùng cách tính (nến phút, mọi ngày Gotobi trong tuần): Sharpe 2003–2011 `+1,35`, 2015–2019 `+0,68`, 2020–2024 `+0,51`.

## Gotobi: khớp lúc nào, lịch nào (tick thật, 2012–2024)

| Khớp so với 09:55:00 Tokyo | 2012–2019, bp (Sharpe) | 2020–2024, bp (Sharpe) |
|---|---:|---:|
| sớm 10 giây | +3,10 (0,86) | +3,40 (0,81) |
| đúng giờ | +3,24 (0,91) | +3,34 (0,79) |
| trễ 1 giây (đang dùng) | +3,12 (0,87) | +3,24 (0,75) |
| trễ 5 giây | +2,67 (0,72) | +2,74 (0,54) |
| trễ 60 giây | +2,60 (0,71) | +2,31 (0,43) |

- Khi chạy thật nên gửi lệnh sớm để khớp trong khoảng 10 giây trước đến đúng 09:55:00. Trễ 5 giây mất khoảng 0,5 bp; danh mục 2020–2024 ước còn `1,65` thay vì `1,71`.
- Dời ngày Gotobi trùng ngày nghỉ Nhật sang ngày làm việc trước đó: **không nhận**. Sharpe 2020–2024 giảm từ 0,75 còn 0,48, nhưng chỉ có 17–21 ngày khác nhau ở mỗi giai đoạn nên phép so này yếu.

## Kiểm lại
- Trên 2015–2019 và 2020–2024, script cho lại số đã biết của Gotobi (+2,2 / +2,5 bp) và PRE_CPI (+16,3 / +10,1; `T00031`: +16,7 / +8,4, do cách tính phí qua đêm khác).
- Tính lại Gotobi 2003–2011 từ nến gốc bằng code riêng, spread tối thiểu 1,5 bp: +4,0 bp, t 3,8. Khi đó 2003 bằng 0 và 2004 thành -0,8: hai năm này nhiều nến không có spread nên lãi ghi ở trên hơi cao.
- Spread vàng 2003–2007 là 6–11 bp, gấp nhiều lần hiện nay. PRE_CPI vẫn hỏng khi xét trước phí.
- Ngày CPI lấy từ FRED có khoảng 13 ngày mỗi năm: có lẽ lẫn ngày công bố hệ số mùa vụ. Nhánh thật cũng dùng danh sách này; chưa sửa.
- FX2 chưa kiểm được trước 2012.

Dữ liệu mới: nến phút USDJPY, EURUSD, XAUUSD, EURJPY 2003-01 đến 2010-12 (191 MB, ước 0,03 USD).
Script: `check_sleeves_2003_2011.py`, `explore_gotobi_execution_2012_2024.py`, `run_trial_no_pre_cpi_oos.py`.
