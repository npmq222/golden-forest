# T00031: giữ vị thế trước tin lớn ở thị trường khác, và ba nhánh đang dùng trên 2012–2014

**Kết luận**

1. **Không thêm nhánh nào.** 1/12 ô qua bước 1 (bán đô la trước FOMC), nhưng ghép vào thì danh mục 2020–2024 giảm 0,11 Sharpe.
2. **Hai nhánh trước tin đều lỗ ở 2012–2014**, ba năm trước giai đoạn tìm ra chúng. Gotobi vẫn lãi.
3. Sharpe OOS `+1,71` của danh mục vì vậy có thể lạc quan. Danh mục chưa đổi: ba năm chỉ có 24 và 39 lệnh.

Luật được commit trước khi chạy (`76b5315`, `a342e57`). Không đọc giá từ 2025.

## A. Ba nhánh trước khi được tìm ra

Lãi sau phí mỗi lệnh. `p` so với ngày khác cùng thứ, cùng giờ. Dấu hiệu tốt theo luật: lãi > 0 và `p` < 0,10.

| Nhánh | 2012–2014 | `p` | 2015–2019 | 2020–2024 | Đạt ở 2012–2014 |
|---|---:|---:|---:|---:|---|
| PRE_CPI (vàng), 39 lệnh | -9,8 bp | 0,720 | +16,7 | +8,4 | không |
| PF_CORE3 (Dow, vàng, EUR trước FOMC), 24 lệnh | -7,7 bp | 0,121 | +11,0 | +6,9 | không |
| Gotobi (bán USDJPY), 213 lệnh | +3,6 bp | 0,121 | +2,2 | +2,5 | sát ngưỡng, lãi cả 3 năm |

- PRE_CPI: 2012 -1,8, 2013 +3,4, 2014 -30,9 bp. Bỏ hai lệnh lỗ nhất thì trung bình là +3,4 bp, trung vị -1,7: số này phụ thuộc vài lệnh.
- PF_CORE3 lỗ do vàng (-23,6 bp trước phí); EUR +3,8, Dow -0,2. Dow thiếu 7/24 kỳ do ngày xấu hoặc thiếu giá.
- Gộp 2012–2024: PRE_CPI +7,2 bp (`p` 0,056, Sharpe 0,43), PF_CORE3 +5,0 bp (`p` 0,006, Sharpe 0,51). Số gộp chứa cả giai đoạn đã dùng để chọn nên vẫn đẹp hơn thật.
- Sharpe ở đây chia rủi ro theo biến động ngày, khác cách tính của các trial cũ, nên không so trực tiếp với `+0,89` và `+0,65`.
- Script Gotobi dùng mọi ngày Gotobi trong tuần (355 lệnh ở 2015–2019, nhánh thật 325), nên số lệnh và bp hơi khác bản tick.
- FX2 chưa kiểm: mô hình cần dữ liệu học trước 2012.

## B. 12 ô mới

Bước 1: lãi sau phí > 0 và `p` < 0,10 ở cả hai giai đoạn (may mắn cho khoảng 0,1 ô). Mỗi ô: bp 2012–2019 / 2020–2024 (`p` / `p`).

| | FX, bán đô la (6 cặp) | Bạc | S&P, Nasdaq | DAX, FTSE, Euro Stoxx, Nikkei |
|---|---|---|---|---|
| FOMC | **+4,0 / +9,3 (0,014 / 0,010)** | +2,4 / -1,3 (0,03 / 0,32) | +8,9 / +30,5 (0,32 / 0,12) | +2,5 / +25,8 (0,60 / 0,08) |
| CPI | -0,5 / +4,3 (0,22 / 0,04) | -8,2 / +1,5 (0,25 / 0,12) | -4,9 / +9,2 (0,77 / 0,13) | -11,1 / -0,4 (0,85 / 0,15) |
| Việc làm | -5,8 / -1,8 (0,64 / 0,17) | -33,7 / -23,3 (0,89 / 0,89) | +5,5 / -4,9 (0,06 / 0,20) | +4,6 / -0,8 (0,05 / 0,13) |

**Bước 2, bán đô la trước FOMC làm nhánh thứ năm:** 2017–2019 thêm +0,008; 2020–2024 bớt 0,113 (InvVol 1,713 → 1,635, EW 1,501 → 1,353).
Tương quan với PF_CORE3 là 0,65–0,73: cùng một cược, chỉ dồn thêm rủi ro vào đó. Ô này cũng không có lãi ở 2012–2014 (-1,3 bp sau spread).

## Kiểm lại

- Chế độ `--check` chỉ in hai nhánh đã biết và số lệnh từng ô, trước khi commit luật.
- Tính lại từ nến phút gốc bằng code riêng: PRE_CPI và PF_CORE3 cùng dấu ở cả ba giai đoạn, ô bán đô la có lãi ở 2015–2019 và 2020–2024. Ba chân của PF_CORE3 khớp từng lệnh, chỉ chênh
  1,1–1,6 bp là hoa hồng và lãi qua đêm; phần còn lại do 7 kỳ Dow bị loại.
- Chỉ số Mỹ trước CPI 2012–2014 chỉ có 11/39 kỳ đủ giá; bốn chỉ số ngoài Mỹ chưa có giá năm 2012.

Script: `scripts/explore_pre_event_breadth_2012_2024.py`, `scripts/check_gotobi_2012_2014.py`.
