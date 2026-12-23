# Chỉnh khối lượng theo biến động dự báo (Dev: danh mục 2017–2019, biến động 2015–2019)

Script [`explore_vol_sizing_2015_2019.py`](../../scripts/explore_vol_sizing_2015_2019.py), module `goldenforest.volforecast`; thiết kế và luật commit ở `e018359`,
trước khi chạy. Không đọc giá 2020+, không ghi trial.

## Kết luận

1. **Không đưa vào danh mục.** Cùng một bộ lệnh, chia theo biến động dự báo làm Sharpe gộp giảm 0,23; đưa mọi nhánh về 1/EWMA20 (không mô hình) giảm 0,09. Cần ít nhất +0,05.
2. **Dự báo biến động thì tốt thật**: sai số QLIKE giảm 10–28% so với EWMA20 trên 4/5 mã (USDJPY chưa có ý nghĩa thống kê). BTC kém hơn, vì chỉ có hơn 250 ngày để học.
3. Mô hình chỉ giữ cho ước lượng chi phí, dừng lỗ và chuẩn hoá nhãn. Cách định cỡ hiện tại giữ nguyên.

## Ba cách định cỡ

| | FX2, Gotobi | BTC | FOMC, CPI |
|---|---|---|---|
| A0, hiện tại | 1/EWMA20 | mục tiêu 10%, trộn EWMA20 và EWMA60 | khối lượng cố định |
| A1 | 1/EWMA20 | 1/EWMA20 | 1/EWMA20 |
| A2 | 1/dự báo | 1/dự báo | 1/dự báo |

Dự báo: log-HAR (1, 5, 22 ngày) trên phương sai 5 phút, thêm VIX, cờ tin lớn sắp tới và cờ thứ Sáu, học lại mỗi 21 ngày, một cấu hình cho mọi mã.

## Kết quả, Sharpe `cfd_real` 2017–2019

| | A0 | A1 | A2 |
|---|---|---|---|
| FX2 | +1,32 | +1,32 | +1,25 |
| Gotobi | +0,93 | +0,93 | +0,87 |
| PF_CORE3 | +0,77 | +0,78 | +0,74 |
| BTC | +1,21 | +1,19 | +0,93 |
| PRE_CPI | +1,03 | +0,78 | +0,84 |
| **5 nhánh, InvVol120** | **+2,50** | +2,44 | +2,31 |
| **5 nhánh, EW** | **+2,41** | +2,29 | +2,14 |

| So với A0 | Thay đổi | Khoảng 90% | Khối lượng xáo: mốc 90% | p | Đạt |
|---|---|---|---|---|---|
| A1 | -0,09 | -0,25 đến +0,06 | +0,09 | 0,83 | không |
| A2 | -0,23 | -0,51 đến 0,00 | +0,08 | 0,94 | không |

- 3 nhánh sự kiện trên 2015–2019: A0 `+1,83`, A1 `+1,80`, A2 `+1,81`. Gần như không đổi, nên phần giảm chủ yếu là chuyện của 2017–2019 và BTC.
- Kết luận không dựa vào một nhánh: giữ nguyên khối lượng của bất kỳ nhánh nào thì A2 vẫn giảm từ 0,11 (giữ BTC) đến 0,25.

## Vì sao dự báo tốt mà không lãi thêm

Chia theo biến động chỉ có lợi khi lãi trung bình không tăng theo biến động. Ở đây lãi có vẻ tăng cùng biến động dự báo (xem sau khi có kết quả, nên chỉ là gợi ý):

| Lãi trung bình mỗi lệnh, % (độ lệch chuẩn) | Biến động thấp | Vừa | Cao |
|---|---|---|---|
| Gotobi | 0,016 (0,11) | 0,012 (0,27) | 0,058 (0,38) |
| PF_CORE3, từng chân | 0,030 (0,10) | 0,044 (0,13) | 0,033 (0,17) |
| PRE_CPI | 0,098 (0,37) | 0,169 (0,50) | 0,244 (0,54) |

Không tăng khối lượng theo biến động dựa vào bảng này: chỉ 62 lệnh CPI, và chọn sau khi đã xem.

## Khác lần đo trước ở đâu

Lần trước (subagent) đo được `+0,12` khi chuyển từ khối lượng cố định sang dự báo, trên 4 nhánh sự kiện 2015–2019. Phép đó có nhánh tuần đáo hạn (đóng góp lớn nhất) và không có FX2, BTC,
còn mốc so của Gotobi là khối lượng cố định chứ không phải cách định cỡ đang dùng. Trên danh mục thật, lợi ích đó không còn.

## Đã kiểm

- A0 khớp chuỗi đã ghi của cả 5 nhánh trên mọi ngày 2017–2019.
- PRE_CPI tính tay cho cùng số (+0,84 và +0,78). Dự báo tương quan 0,96–0,98 với bản HAR viết độc lập trước đó.
- Test: 109/109 qua, trong đó 4 test mới (gồm test không nhìn trước tương lai).

## Giới hạn

- Danh mục chỉ có 3 năm; khoảng 90% của A2 chạm 0. Kết luận là "không có lý do để đổi", chưa phải "chắc chắn có hại".
- Biến động ngày được dùng thay cho biến động của từng cửa sổ giữ lệnh.
