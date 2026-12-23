# Sửa lỗi chi phí và chấm lại FX2 + 5 nhánh (2026-12-23)

Quang duyệt một lần chấm lại trên 2020–2024. Trial `T00019` (FX2) và `T00020` (5 nhánh), commit `82a66d4`, script `scripts/run_trial_fixes_oos.py`.
Luật quyết định được commit trước khi chạy.

## Kết luận

1. **FX2 không còn được gọi là nhánh ML.** FX2 đạt `+0,78`, luật carry không ML đạt `+1,09` (`cfd_real`). Chênh lệch `-0,31`, khoảng 90% `[-1,41; +0,73]`.
   Khoảng này rộng, nên kết quả là "chưa chứng minh được ML giúp ích", không phải "ML làm hại".
2. **5 nhánh giảm nhẹ và vẫn chưa qua cổng 2,0:** InvVol `+1,944` → `+1,829`, EW `+1,748` → `+1,673`. Đây vẫn là số sau chọn lọc, vì 5 nhánh được chọn sau khi đã
   thấy OOS của chính chúng.
3. **Lãi OOS của FX2 gần như chỉ đến từ 2024** (`+3,25`); bốn năm còn lại `+0,61 / +0,18 / -0,27 / -0,11`.

## Đã sửa gì

| Lỗi | Sửa |
|---|---|
| Swap EURUSD, USDJPY coi lãi suất ngoại tệ bằng 0 | Lãi suất tiền gửi ECB (API của ECB) và lãi suất BoJ (nhập tay) trong `research/calendar/policy_rates.csv`, đọc qua `goldenforest.rates`; dùng cả ở điểm chọn lệnh lẫn chi phí |
| Vàng, bạc tính phí và markup như FX | 37,5 mỗi triệu mỗi chiều; markup `cfd_mkp` 2,5% |
| Lệnh FX2 giữ 14–17 đêm qua cuối năm | Bỏ các dòng giữ quá 6 đêm |
| Kiểm định khối không kiểm được lợi thế | Đảo dấu ngẫu nhiên theo khối 20 ngày, ở cả hai script có lỗi |
| 5 seed quá nhiễu | 20 seed (0–19) |

Không đổi tham số giao dịch nào. Lãi suất ngoại tệ mới có cho EUR và JPY; swap của 8 cặp G10 khác vẫn coi lãi suất đó bằng 0, nên đừng dùng `cfd_real` của chúng.

## Kết quả, `cfd_real`

| | Dev 2017–2019 | OOS cũ | OOS mới | OOS mới từng năm 2020 → 2024 |
|---|---|---|---|---|
| FX2 | +1,32 | +0,93 | **+0,78** | 0,61 / 0,18 / -0,27 / -0,11 / 3,25 |
| Luật carry không ML | -0,89 | +1,53 | **+1,09** | -0,47 / 0,67 / 2,26 / 1,34 / 1,13 |
| Gotobi | +0,93 | không đổi | +0,81 | 1,69 / 0,14 / 2,20 / -1,24 / 0,70 |
| PF_CORE3 | +0,77 | +0,65 | +0,65 | 1,57 / -1,85 / 1,80 / 1,07 / 1,72 |
| BTC | +1,21 | không đổi | +0,74 | 2,15 / 0,81 / -0,01 / 0,01 / 0,73 |
| PRE_CPI | +1,04 | | +0,87 | 1,21 / 0,33 / 0,83 / 0,97 / 1,12 |
| **5 nhánh InvVol** | +2,50 | +1,944 | **+1,829** (CI95 0,91–2,61) | 3,40 / -0,26 / 2,08 / 0,92 / 3,12 |
| **5 nhánh EW** | +2,41 | +1,748 | **+1,673** (CI95 0,75–2,51) | 3,12 / -0,79 / 2,37 / 0,29 / 3,55 |

- Bốn nhóm 5 seed rời nhau của FX2 trên OOS: `+0,41 / +0,15 / +0,76 / +0,48`. Con số cũ `+0,93` (seed 0–4) cũng nằm trong mức dao động này.
- Trên Dev, FX2 hơn carry `+2,21` (khoảng 90% `[0,97; 3,44]`), nhưng lợi thế đó không lặp lại trên OOS.
- Tương quan ngày giữa các nhánh trên OOS đều trong khoảng ±0,06.

## Tác động từng bản sửa (chỉ Dev, 5 seed; không tách trên OOS để khỏi đọc thêm)

| Sửa swap | Bỏ lệnh cuối năm | FX2 | Carry |
|---|---|---|---|
| | | +0,39 | -0,93 |
| có | | +0,54 | -1,17 |
| | có | +0,85 | -0,68 |
| có | có | +0,96 | -0,89 |

## Đã kiểm

- Tắt hết bản sửa thì hàm dựng FX2 cho lại đúng chuỗi cũ trên Dev (lệch 0).
- Carry viết lại từ đầu (swap, hạng, luật giữ lệnh riêng) khớp chuỗi của script trên Dev, không ngày nào khác.
- Test: 99/99 qua, trong đó 5 test mới cho lãi suất, swap và phí.

## Giới hạn

- Lãi suất ECB và BoJ là lãi suất chính sách, không phải swap thật của sàn; markup 1,5% vẫn là giả định.
- Lãi suất BoJ nhập tay theo các mốc công bố, chưa đối chiếu với tệp số liệu gốc.
- Hiệu Sharpe trên 5 năm có sai số khoảng ±1, nên phép so này chỉ phát hiện được khác biệt lớn.
