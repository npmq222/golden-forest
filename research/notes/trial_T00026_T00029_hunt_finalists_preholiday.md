# 22 ứng viên của đợt săn trên 2020–2024, và nhánh trước ngày nghỉ (`T00026`–`T00029`, 2026-12-24)

**Kết luận: không thêm gì vào danh mục.** 1/21 ứng viên chấm được còn dùng được (mua chỉ số Mỹ trước ngày nghỉ), nhưng đưa vào danh mục thì không đạt luật. Danh mục vẫn là 4 nhánh, InvVol `+1,71`.

Luật của từng bước commit trước khi chạy: `374bb48`, `9d9548c`, `da72307`.

## `T00026`: 22 ứng viên

Script [`confirm_features_2020_2024.py`](../../scripts/confirm_features_2020_2024.py). Bảng giá 19 mã đến 2024 trùng bảng cũ đến 2019; mọi quyết định cũ tái lập 100%. Không chấm được `putcall_extreme` (dữ liệu dừng 2019-10).

| Ứng viên | ic 2017–19 | ic 2020–24 | p | Ròng 2017–19, bp | Ròng 2020–24, bp | |
|---|---|---|---|---|---|---|
| `preholiday` | +0,348 | +0,265 | 0,087 | +26,7 | +20,5 | **giao dịch được**, 5/5 năm dương |
| `activity_mom_rev_fx` | +0,006 | +0,021 | 0,079 | -1,9 | -1,3 | sống, lỗ vì phí |
| `silver_residual_revert_60m` | +0,002 | +0,009 | 0,087 | -16,0 | -13,4 | sống, lỗ vì phí |
| `spx_lead_riskfx_1h` | -0,001 | +0,032 | 0,004 | -1,3 | -1,4 | trượt: 2017–19 âm; lãi gộp chỉ 0,17 |
| `turnaround_tuesday` | +0,222 | +0,095 | 0,22 | +13,0 | +20,6 | trượt |
| `halfhour_reversal` | +0,021 | +0,000 | 0,48 | -1,1 | -1,5 | **tín hiệu mạnh nhất đến 2019 đã mất** |
| `efficiency_switch_4h` | +0,019 | +0,001 | 0,43 | -1,8 | -1,5 | mất; không giữ làm feature nữa |
| `yield10_20d_equity` | +0,097 | -0,010 | 0,45 | +12,7 | -9,5 | mất; không giữ làm feature nữa |
| 13 ứng viên còn lại | | | 0,036–0,91 | | | trượt |

May mắn cho khoảng 2 ứng viên qua mốc p 0,10; ở đây 6 qua mốc p, 3 qua đủ điều kiện.

## `T00027`: nhánh trước ngày nghỉ

Mua S&P, Nasdaq, Dow lúc 15:55 hai ngày làm việc trước ngày lễ, bán 15:55 ngày liền trước lễ. Script [`run_trial_preholiday.py`](../../scripts/run_trial_preholiday.py).

| | 2012–2019 | 2020–2024 |
|---|---|---|
| Sharpe / mốc 90% lịch ngẫu nhiên | +0,74 / +0,50 | +0,66 / +0,66 (p 0,099) |
| Lãi ròng mỗi lệnh (ngày thường) | +16,7 bp (+2,4) | +19,3 bp (+3,5) |
| Bỏ 3 ngày tốt nhất | +0,50 | +0,25 |

| Danh mục, 4 → 5 nhánh | 2017–2019 | 2020–2024 |
|---|---|---|
| InvVol 120 ngày | 2,17 → 1,91 | 1,71 → 1,68 |
| Chia đều | 2,03 → 2,10 | 1,50 → 1,66 |
| Trung bình thay đổi (cần +0,05 ở cả hai) | **-0,10** | +0,06 |

Kết quả 2020–2024 của hiệu ứng này đã biết từ `T00022`, nơi ghi rõ là sẽ không tách riêng. Lần tách này là do Quang mở 2020–2024 cho thăm dò; bằng chứng vì thế yếu.

## `T00028`–`T00029`: chia tỷ trọng theo toàn bộ lịch sử

Lý do thử: PF_CORE3 và PRE_CPI chỉ có lãi lỗ ở 3% và 5% số ngày, nên biến động 120 ngày của chúng nhảy 3–4 lần. Script [`run_trial_expanding_weights.py`](../../scripts/run_trial_expanding_weights.py), một cấu hình.

| Sharpe | 2017–2019 | 2020–2024 |
|---|---|---|
| 4 nhánh, InvVol 120 ngày (đang dùng) | 2,17 | **1,71** |
| 4 nhánh, toàn bộ lịch sử | 2,24 | 1,60 |
| 5 nhánh, toàn bộ lịch sử | 2,07 | 1,75 |

Không tốt hơn ở cả hai giai đoạn: **không đổi**. Không thử thêm cách chia nào khác trên cùng dữ liệu.

## Cần gì để qua cổng 2,0

Nếu nhánh mới không tương quan với danh mục và tỷ trọng tối ưu, danh mục 1,71 cần một nhánh Sharpe khoảng **1,0** (`sqrt(2² - 1,71²)`). Nhánh cỡ 0,6 một mình không đủ, và chia lại tỷ trọng cũng không.
