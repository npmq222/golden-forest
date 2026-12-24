# Danh mục không BTC trên 2020–2024 (2026-12-24, `T00021`)

Quang không đánh BTC, nên nhánh `BTCUSD_T4_BRK_d10` rời danh mục. Bốn nhánh còn lại (FX2, Gotobi, PF_CORE3, PRE_CPI) được chấm một lần trên 2020–2024.
Commit `761b536`, script `scripts/run_trial_no_btc_oos.py`; luật commit trước khi chạy.

## Kết quả, `cfd_real`

| | 2017–2019 | 2020–2024 | Khoảng 95% | Bỏ 3 ngày tốt nhất | 2020 → 2024 |
|---|---|---|---|---|---|
| **4 nhánh InvVol** | +2,17 | **+1,71** | 0,85 – 2,44 | +1,53 | 2,99 / -0,48 / 2,24 / 0,95 / 3,03 |
| **4 nhánh EW** | +2,03 | **+1,50** | 0,62 – 2,29 | +1,29 | 2,58 / -1,22 / 2,40 / 0,31 / 3,47 |
| 5 nhánh InvVol (`T00020`) | +2,50 | +1,83 | 0,91 – 2,61 | | 3,40 / -0,26 / 2,08 / 0,92 / 3,12 |
| 5 nhánh EW (`T00020`) | +2,41 | +1,67 | 0,75 – 2,51 | | 3,12 / -0,79 / 2,37 / 0,29 / 3,55 |

- Cổng 2,0: **không qua**.
- Bỏ BTC làm giảm 0,12 (InvVol, khoảng 90% -0,46 đến +0,21) và 0,17 (EW, -0,48 đến +0,11): không phân biệt được với 0.
- Các chế độ phí khác, InvVol / EW: `fut_0x` +1,88 / +1,65, `cfd_mkp` +1,73 / +1,51.

## Cần nhớ khi đọc số

- Bốn nhánh được chọn sau khi đã thấy kết quả 2020–2024 của chính chúng, nên đây là ước lượng cao, không phải phép thử sạch.
- 2021 âm ở cả hai cách ghép; phần của 2024 dựa nhiều vào FX2 (+3,25 riêng năm đó).
- Hai nhánh sự kiện chỉ có lãi lỗ trong 37 ngày (PF_CORE3) và 63 ngày (PRE_CPI) trên cả 5 năm, nhưng chiếm khoảng một nửa rủi ro của bản InvVol.
- FX2 vẫn là nhánh thua luật carry không ML trên 2020–2024 (`T00019`). Không thử thay ở đây, vì sẽ là chọn theo OOS.
- Muốn từ 1,71 lên 2,0 cần thêm một nhánh không tương quan có Sharpe khoảng 1,0 (√(1,71² + 1,03²) = 2,0, với tỷ trọng tối ưu).

## Đã kiểm

- Script chỉ chạy tiếp khi tái lập đúng 6 con số của `T00020` từ cùng chuỗi ngày.
- Tính lại bằng mã viết riêng: InvVol +1,713, EW +1,501, trùng kết quả.
- Test: 118/118 qua.
