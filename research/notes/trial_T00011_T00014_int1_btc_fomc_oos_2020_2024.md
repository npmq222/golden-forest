# Báo cáo Trial OOS `2020–2024`: `T00011`–`T00014` (`BTC_T4_BRK`, `PF_CORE3` & ghép cùng `INT 1`)

- **Commit code sạch (`dirty=False`):** `e980517` ([`scripts/run_trial_int1_btc_fomc_oos.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/run_trial_int1_btc_fomc_oos.py)).
- **Kiểm định kỹ thuật:** `pytest -q`: **`94/94` pass**. Đối chiếu `Dev (≤2019)` khớp tuyệt đối trước khi chạm `2020–2024`:
  - `BTCUSD_T4_BRK_d10` (`17-05..19`): `+1,404 / +1,354 / +1,305`.
  - `PF_CORE3` **100% tick thật `fill.py`** (`15–19`, `113` lệnh): `+1,169 / +1,127 / +1,091` (khớp sát M1 `+1,17 / +1,13 / +1,09`).
  - `FX2_MLP_SW_k0.50` (`17–19`): **`corr = 1,000000`** (`+0,499` vs `+0,499`).
  - `G1a_GOTOBI_S` (`17–19`): `+0,927` (`assert n_nights == 0`).
- **Bảo mật dữ liệu:** **0** lần đọc holdout `2025+` (mù 100%). Toàn bộ `T00001`–`T00010` được giữ nguyên append-only trong [`research/trials.jsonl`](file:///D:/Projects/golden-forest/golden-forest-extracted/research/trials.jsonl).

---

## 1. Bảng tổng hợp OOS `2020–2024` (mặc định: **`cfd_real`**, cổng `> 2,0`)

| Trial | Chiến lược / Danh mục | `0x` | **`mkp`** | **`cfd_real` (mặc định)** | `nT3_real` | `p_sign` | `CI95 (b=5)` | **`8Y / 10Y` (`real`)** | `yr_real [20..24]` | Gate `>2,0` |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **`T00011`** | `BTCUSD_T4_BRK_d10` (`0` ML, M1) | `+0,880` | `+0,810` | **`+0,740`** | `+0,457` | `0,0525` | `[-0,24, +1,60]` | **`+0,941`** *(7,5Y)* | `[+2,15,+0,81,-0,01,+0,01,+0,73]` | False |
| **`T00012`** | `PF_CORE3` Pre-FOMC 24h (`0` ML, tick) | `+0,764` | `+0,720` | **`+0,649`** | `+0,204` | `0,0805` | `[-0,26, +1,43]` | **`+0,867`** *(10Y)* | `[+1,57,-1,84,+1,81,+1,05,+1,70]` | False |
| *Ref* | `INT 1` (`FX2_MLP_SW + Gotobi`, tick) | `+1,201` | `+1,077` | `+1,220` | — | — | — | `+1,132` *(8Y)* | — | *(Ref)* |
| **`T00013`** | **`PORT3`** (`INT 1 + BTC`) `InvVol120d` | `+1,445` | `+1,298` | **`+1,372`** | `+1,170` | `0,0020` | `[+0,39, +2,28]` | **`+1,442`** *(8Y)* | `[+2,65,+1,44,+1,24,-0,30,+1,85]` | False |
| **`T00013`** | **`PORT3`** (`INT 1 + BTC`) `EW (2019-sc)` | `+1,492` | `+1,349` | **`+1,437`** | `+1,231` | `0,0015` | `[+0,45, +2,36]` | **`+1,461`** *(8Y)* | `[+2,56,+1,76,+1,20,-0,54,+2,15]` | False |
| **`T00014`** | **`PORT4`** (`INT 1 + PF + BTC`) `InvVol120d` | **`+1,930`** | **`+1,785`** | **`+1,818`** | **`+1,645`** | **`0,0005`** | **`[+0,93, +2,63]`** | **`+1,774`** *(8Y)* | **`[+3,45,+0,24,+1,63,+0,83,+2,80]`** | False |
| **`T00014`** | **`PORT4`** (`INT 1 + PF + BTC`) `EW (2019-sc)` | `+1,651` | `+1,512` | **`+1,534`** | **`+1,325`** | **`0,0005`** | **`[+0,64, +2,34]`** | **`+1,633`** *(8Y)* | `[+2,88,-0,19,+1,97,+0,28,+2,79]` | False |

*(Dải 3-seed `FX2`: `T00013 InvVol = [+1,06, +1,54]`; `T00014 InvVol = [+1,46, +1,85]`.)*

---

## 2. Phân rã chi tiết & Độ bền

### `T00011` — `BTCUSD_T4_BRK_d10` (`2017-05..2024-12`, `0` ML)
- **Chất lượng dữ liệu:** spread trung vị giảm mạnh từ `143,9 bp (2017–2019)` xuống **`27,2 bp` (cả giai đoạn `2017–2024`)**, `max|r_1d| = 0,321`, **`n_jmp50 = 0`**.
- **Độ nhạy:** `δ=0,00: +0,667` | **`δ=0,10: +0,740`** | `δ=0,25: +0,793` | `fee_hi ($52,5/M): +0,739`. Turnover: `6,65×/năm`, `max_dd = -0,219`.
- **So với Buy-and-Hold BTC (`vt10%`):** `BTC_BH_real = +1,017`, **`corr_BH = +0,241`** — né sạch cú sập `-65%` năm `2022` (`sh = -0,01`).

### `T00012` — `PF_CORE3_PRE_FOMC_24H` (`2015–2024`, `0` ML, 100% tick thật)
- **KHÔNG bị chết sau 2019:** `4/5` năm OOS dương (`2020: +1,57`, `2021: -1,84`, `2022: +1,81`, `2023: +1,05`, `2024: +1,70`), **gộp 10 năm `9/10` năm dương (`0x=+0,963, mkp=+0,919, real=+0,867`)**!
- **Cả 3/3 mã đều dương OOS `2020–2024` (`n=37` kỳ họp):**
  - `USA30IDXUSD`: `bp(0/r) = +13,99 / +12,55`, `sh = +0,65 / +0,58`
  - `EURUSD`: `bp(0/r) = +6,94 / +5,77`, `sh = +0,60 / +0,50`
  - `XAUUSD`: `bp(0/r) = +3,53 / +2,09`, `sh = +0,23 / +0,14`
- **Độ nhạy:** `fee_hi: +0,617` | `lat2s: +0,659` | `lat5s: +0,666` (cực kỳ trơ với độ trễ & phí).

### Ma trận tương quan OOS `2020–2024` (`cfd_real`, **`|corr| ≤ 0,057`** ở cả 6 cặp!)
| Nhánh | `FX2` | `Gotobi` | `PF_CORE3` | `BTC_T4_BRK` |
|---|---:|---:|---:|---:|
| `FX2_MLP_SW_k0.50` | `1,000` | `+0,031` | `-0,057` | `-0,038` |
| `G1a_GOTOBI_S` | `+0,031` | `1,000` | `-0,012` | `-0,024` |
| `PF_CORE3` | `-0,057` | `-0,012` | `1,000` | `+0,007` |
| `BTCUSD_T4_BRK_d10` | `-0,038` | `-0,024` | `+0,007` | `1,000` |

---

## 3. Lưu ý phương pháp luận thẳng thắn (tránh tự lừa)

1. **Chênh lệch giữa `PORT4 InvVol120d (+1,818)` và `EW (+1,534)`:** vì `PF_CORE3` chỉ mở lệnh `~8` ngày/năm (còn lại trả về `0`), độ lệch chuẩn trượt 120 ngày của nó nhỏ nên `InvVol120d` tự động dồn tỷ trọng notional lớn hơn vào `PF_CORE3` (kéo `max_dd` xuống `-0,0128` và nâng Sharpe lên `+1,818` — trùng khớp `2020/2022/2024` rất đẹp). Con số **công bằng và an toàn hơn để kỳ vọng dài hạn là `EW = +1,534` (`8Y: +1,633`, khớp sát lý thuyết `√4 × 0,78 = +1,56`)**.
2. **Lưu ý về `blkShuf500`:** dịch vòng từng nhánh độc lập vẫn giữ nguyên trung bình dương của từng nhánh và tương quan `≈ 0`, nên nó không phải kiểm định mean `> 0` hợp lệ cho danh mục trực giao (kiểm định đúng là **`p_sign = 0,0005`** và **`CI95 (b=5) = [+0,93, +2,63]` / `[+0,64, +2,34]`**).
3. **Trạng thái cổng holdout `> 2,0`:** cả 4 trial **chưa vượt `> 2,0`** trên chi phí mặc định `cfd_real` (`T00014` cao nhất đạt `+1,818` `InvVol120d` / `+1,930` ở `fut_0x` / `+1,534` `EW`), dù **`2020–2024` đã được quan sát**. **Holdout `2025+` vẫn mù 100%.**
