# Kiểm toán 10 năm (`2015–2024`) hai cơ chế sống sót OOS: `FX Swap-Adj / G10` & `Tokyo Gotobi / Home-Session Flows`

- **Phạm vi:** `2015–2024` tách biệt rõ **`Dev (2015–2019 / 2017–2019)`** và **`OOS (2020–2024)`**.
- **Bảo mật dữ liệu:** **0** lần đọc holdout `2025+`, **0** ghi vào `research/trials.jsonl`, chi phí dữ liệu `\$0`.
- **Kiểm toán chi phí swap (3 chế độ bắt buộc):**
  - `spot_0x`: chỉ bid/ask + commission (`0` swap/carry).
  - `markup_only`: phạt đối xứng **`-1,5%/năm` cả 2 chiều Long/Short** (`0` carry credit — kiểm định bi quan nhất).
  - `cfd_1x`: `_swap_cost_frac` hiện tại (giả định `r_foreign = 0%`, chính xác cho `USDJPY` và `EURUSD 2015–2022`).
- **Parity M1 vs Tick thật (`EURUSD + USDJPY`, `H2d`, `2015–2024`):** `matched=4.803`, **`corr = 0,999995`**, `med|diff| = 1,15e-03 R`. Toàn bộ nhánh `G1`/`G2` đều qua `assert rollovers == 0`.
- **Scripts:** [`audit_s1_carry_g10_2015_2024.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/audit_s1_carry_g10_2015_2024.py) · [`audit_gotobi_fixing_2015_2024.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/audit_gotobi_fixing_2015_2024.py).

---

## 1. Trụ cột 1 — Bóc tách `FX2 | MLP_RG | R5b_SWAP_ADJ` & mở rộng G10

### 1.1. Bóc tách pháp y trên tick thật (`EURUSD + USDJPY`, `H2d`)

| Chiến lược | `Dev (17–19)` `0x / mkp / cfd` | `OOS (20–24)` `n` | `bps0` | `OOS` `0x / mkp / cfd` | `p (0x / mkp)` | `OOS yr [20..24] (0x)` |
|---|---|---:|---:|---|---|---|
| `B4_LONG_USD_FX2` (0 ML) | `-0,97 / -1,23 / -0,93` | 801 | `+2,59` | `+0,50 / +0,27 / +0,63` | `0,142 / 0,290` | `[-1,0,+2,4,+1,7,-0,2,-0,3]` |
| `B_CARRY_Y3M_Q20_FX2` (0 ML) | **`-0,98 / -1,24 / -0,94`** | 498 | **`+12,55`** | **`+1,39 / +1,19 / +1,53`** | **`0,002 / 0,005`** | `[-0,5,+2,2,+1,6,+2,0,+1,4]` |
| `FX2_MLP_SW_k0.00` | `+0,13 / -0,10 / -0,08` | 507 | `+0,66` | `+0,37 / +0,18 / +0,19` | `0,213 / 0,355` | `[+0,9,+2,1,-1,0,-1,4,+0,7]` |
| `FX2_MLP_SW_k0.25` | `+0,13 / -0,09 / -0,02` | 509 | `+4,43` | `+0,73 / +0,54 / +0,67` | `0,057 / 0,115` | `[+1,1,+2,1,-0,9,-0,3,+1,6]` |
| **`FX2_MLP_SW_k0.50`** | **`+0,50 / +0,26 / +0,39`** | **511** | **`+5,51`** | **`+0,91 / +0,72 / +0,93`** | **`0,031 / 0,071`** | `[+0,9,+2,1,-0,7,+0,2,+2,0]` |
| **`FX2_MLP_SW_k1.00`** | **`+0,48 / +0,22 / +0,43`** | **495** | **`+8,74`** | **`+1,29 / +1,10 / +1,36`** | **`0,004 / 0,008`** | `[+1,1,+2,0,-0,3,+1,7,+2,0]` |
| `FX2_MLP_SW_k2.00` | `-0,08 / -0,33 / -0,08` | 502 | `+6,88` | `+1,12 / +0,93 / +1,26` | `0,010 / 0,028` | `[+0,4,+2,0,-0,1,+2,2,+1,2]` |
| `FX2_RankIC_SW_k0.50` | `+0,66 / +0,44 / +0,50` | 451 | `-1,13` | `-0,07 / -0,24 / -0,24` | `0,563 / 0,708` | `[+0,6,-0,3,-1,8,-0,4,+1,4]` |
| `FX2_Ridge_1e4_SW_k0.50` | `-0,47 / -0,70 / -0,50` | 474 | `+7,22` | `+0,82 / +0,63 / +0,96` | `0,034 / 0,086` | `[+1,0,+1,1,+0,4,+1,5,+0,3]` |

**Phát hiện quan trọng nhất:** `FX2_MLP_SW_k0.50` **KHÔNG phải chỉ ăn theo USD bull trend (`corr = +0,11` với `B4_LONG_USD` và `B_CARRY_ALL`)**:
- **Cả 4/4 ô `(symbol × side)` đều dương trên `spot_0x` (`2020–2024`):**
  - `EURUSD LONG`: `n=78, mean_R0=+0,0551, bps0=+0,90, sum_R0=+4,3`
  - `EURUSD SHORT`: `n=174, mean_R0=+0,0895, bps0=+4,08, sum_R0=+15,6`
  - `USDJPY LONG`: `n=170, mean_R0=+0,1139, bps0=+9,55, sum_R0=+19,4`
  - `USDJPY SHORT`: `n=89, mean_R0=+0,1063, bps0=+4,60, sum_R0=+9,5`
- Trong khi `B_CARRY_Y3M_Q20` sụp **`-0,98`** ở `2017–2019`, **`MLP_SW`** giữ dương cả hai giai đoạn (`k=0,5: +0,50 → +0,91`; `k=1,0: +0,48 → +1,29`), và hoạt động theo **cao nguyên rộng `k ∈ [0,25, 2,00]`** lẫn trên **`Ridge_1e4` (`+0,82 / +0,63 / +0,96`)**.

### 1.2. Mở rộng sang 7 Majors (`FX7`) & 10 cặp G10 (`FX10`) — **KHÔNG tổng quát tốt**

- **`FX7` (7 Majors, `H1d/H2d/H5d`):** `H1d` toàn bộ âm (`-0,49..-0,01`); `H2d MLP_k0.5`: `Dev +0,10/-0,25/-0,09` | `OOS -0,05/-0,34/+0,12`; `H5d MLP_k0.5`: `Dev -0,32` | `OOS +0,39/+0,03/+0,54 (p0=0,200)`.
- **`FX10` (10 G10):** tốt nhất là `FX10_H2d_MLP_RG_k0.5`: `Dev +0,17/-0,15/-0,05` | `OOS +0,52/+0,22/+0,57 (p0=0,117)`.
- **Trung hòa USD (`XS2`):** **SỤP toàn bộ** (`FX7_H5d_XS2_RankIC/Ridge: Dev +1,10/+1,45 → OOS -0,36/-0,45`; `FX10_H2d_XS2`: `OOS -0,28..-1,54`).
- **Kết luận:** Lợi thế `MLP_SW` tập trung rõ ở **`EURUSD + USDJPY`** (spread thấp nhất, `r_foreign ≈ 0%` sát thực tế nhất); thêm 5 cặp Majors nhiễu hơn chỉ làm loãng.

---

## 2. Trụ cột 2 — Gotobi Tokyo Fixing (`G1`) & Breedon-Ranaldo (`G2`) (`0` ML, `0` swap, `assert rollovers == 0`)

### 2.1. `G1` — Gotobi Tokyo Fixing (đủ 10 năm `2015–2024`)

| Nhánh (`0` ML, `0` swap) | `n` (10Y) | `Dev (15–19)` `bps` (`sh`) | `OOS (20–24)` `bps` (`sh`) | **`10Y (15–24)` `bps` (`sh`, `p`, `năm+`)** |
|---|---:|---|---|---|
| `G1a_UJ_POST_1300_S` (tick thật) | 649 | `+2,83` (`+0,86`) | **`+3,44`** (`+1,08`) | **`+3,14` (`+0,95`, `p=0,004`, `8/10+`)** |
| `G1a_UJ_POST_1400_S` (tick thật) | 649 | `+3,32` (`+1,01`) | `+3,02` (`+0,83`) | **`+3,17` (`+0,93`, `p=0,002`, `8/10+`)** |
| **`G1a_UJ_POST_1500_S`** (tick thật) | **649** | **`+2,86` (`+0,90`)** | **`+3,24` (`+0,81`)** | **`+3,05` (`+0,86`, `p=0,004`, `9/10+`)** |
| `G1a_UJ_POST_1600_S` (tick thật) | 649 | `+3,27` (`+0,94`) | `+1,76` (`+0,26`) | `+2,52` (`+0,61`, `p=0,024`, `7/10+`) |
| `G1c_EURJPY_POST_S` (M1) | 650 | `+3,12` (`+0,73`) | `+1,87` (`+0,47`) | **`+2,49` (`+0,61`, `p=0,029`, `7/10+`)** |
| `G1c_GBPJPY_POST_S` (M1) | 650 | `+3,49` (`+0,52`) | `+1,39` (`+0,32`) | `+2,44` (`+0,43`, `p=0,094`, `6/10+`) |
| **`G1d_UJ_POST_15_EOM`** (`ngày ≥ 25`) | **165** | `+2,66` (`+0,41`) | **`+7,64` (`+1,39`)** | **`+5,14` (`+0,88`, `p=0,002`, `8/10+`)** |
| `G1d_UJ_POST_15_MID` (`ngày < 25`) | 484 | `+2,93` (`+0,80`) | `+1,75` (`+0,11`) | `+2,34` (`+0,47`, `p=0,082`, `7/10+`) |
| `G1b_UJ_PRE_GOT_L` | 569 | `+0,18` (`+0,48`) | `+0,38` (`+0,17`) | `+0,28` (`+0,34`, `p=0,150`, `6/10+`) |
| `G1b_UJ_PRE_OTH_S` (control) | 1.387 | `+0,08` (`-0,14`) | `-1,33` (`-1,48`) | `-0,62` (`-0,80`, `p=0,992`) |

→ **Xác nhận dòng tiền cơ học thật 100%:** cao nguyên rất rộng `13:00–16:00 JST` (`+2,52..+3,17 bps`, `p = 0,002–0,024`), lan sang cả `EURJPY` (`+2,49 bps, p=0,029`) & `GBPJPY` (`+2,44 bps`), và **mạnh gấp đôi vào cuối tháng (`+5,14 bps`)** đúng với nhu cầu thanh toán nhập khẩu Nhật.

### 2.2. `G2` — Breedon & Ranaldo (2013) Home-Session Depreciation — **ĐÃ LOẠI**
- Rổ tổng `G2_BASKET_HOME_DEPR` (`n=30.008`): `Dev -0,71 bps (-0,55)` | `OOS -1,38 bps (-1,18)` | **`10Y -1,05 bps (-0,88, p=0,997, 1/10+)`**.
- Duy nhất `G2_LDN_EURUSD_S_DEPR` (`03:00→08:00 NY`, tick thật, `n=2.409`) dương nhẹ cả hai nửa: `Dev +2,00 bps (+1,06)` | `OOS +0,34 bps (-0,00)` | `10Y +1,17 bps (+0,52, p=0,066, 8/10+)`.

---

## 3. Ghép danh mục trung thực 8 năm (`2017–2024`, 100% tick thật)

| Danh mục | Cách ghép | Chế độ phí | `Dev (17–19)` | **`OOS (20–24)` (`nT3`, `p`, `blkP`)** | **`8Y (17–24)` (`p`)** | `yr [17..24]` |
|---|---|---|---:|---|---|---|
| **`INT 1`**: `FX2_MLP_SW_k0.50` + `G1a_UJ_POST_1500_S` (`corr = +0,03`) | `InvVol120d` | `spot_0x` | `+1,01` | **`+1,21`** (`+0,99`, `0,005`, `0,0149`) | **`+1,14` (`0,001`)** | `[+0,8,+0,7,+1,5,+1,9,+1,5,+1,3,-0,5,+1,8]` |
| **`INT 1`**: `FX2_MLP_SW_k0.50` + `G1a_UJ_POST_1500_S` | `InvVol120d` | **`markup_only`** | `+0,84` | **`+1,09`** (`+0,85`, `0,012`, `0,0149`) | **`+1,00` (`0,004`)** | `[+0,7,+0,5,+1,3,+1,8,+1,3,+1,3,-0,7,+1,7]` |
| **`INT 1`**: `FX2_MLP_SW_k0.50` + `G1a_UJ_POST_1500_S` | `InvVol120d` | `cfd_1x` | `+0,93` | **`+1,23`** (`+1,01`, `0,004`, `0,0100`) | **`+1,13` (`0,001`)** | `[+0,7,+0,6,+1,4,+1,8,+1,3,+1,3,-0,3,+2,0]` |
| `INT 1` | `EW` | `spot_0x / mkp / cfd` | `+0,94/+0,73/+0,84` | `+1,19 / +1,04 / +1,21` (`p=0,003..0,012`) | `+1,10 / +0,93 / +1,08` | `7/8` năm dương |
| `INT 2` (+ `UJ_PRE_OTH_S`) | `InvVol120d` | `0x / mkp / cfd` | `+0,61/+0,48/+0,55` | `+0,21 / +0,11 / +0,22` | `+0,35 / +0,24 / +0,34` | **Loại** |
| `INT 3` (`FX10 + JPY4 + G2`) | `InvVol120d` | `0x / mkp / cfd` | `+0,08/-0,09/-0,04` | `-0,03 / -0,18 / +0,01` | `+0,01 / -0,15 / -0,01` | **Loại** |
| `INT 4` (`FX7 + UJ + G2`) | `InvVol120d` | `0x / mkp / cfd` | `+0,54/+0,41/+0,47` | `-0,19 / -0,35 / -0,10` | `+0,13 / -0,02 / +0,15` | **Loại** |

## 4. Đánh giá thẳng thắn — vị thế hiện tại

- **Ta đang nắm 2 lợi thế THẬT, 100% tick thật, không tương quan (`+0,03`), sống 8–10 năm (`2015–2024`):**
  1. `FX2_MLP_SW` (`EURUSD + USDJPY`, `H2d`, chịu được cả phạt `-1,5%/năm` hai chiều) — **không phải beta USD (`corr=+0,11`)**.
  2. `G1a_UJ_POST_1500_S` (`USDJPY`, `0` ML, `0` swap, cao nguyên `13:00–16:00 JST`, lan sang `EURJPY/GBPJPY`, mạnh gấp đôi cuối tháng).
  - Ghép 2 nhánh (`INT 1`) đạt **`8Y Sharpe = +1,00..+1,14`, `p = 0,001–0,004`, `7/8` năm dương**.
- **Khoảng cách tới cổng holdout `> 2,0`:** về mặt toán học, 2 nhánh trực giao mỗi nhánh `~0,8–0,9` chỉ cho tối đa `√2 × 0,85 ≈ 1,2`. Muốn vượt **`> 2,0`** trung thực trước khi mở holdout `2025+`, ta cần thêm **2–3 nhánh hoàn toàn trực giao khác (hoặc xem xét lại cổng `> 2,0` theo thực tế CFD bán lẻ — holdout `2025+` vẫn đang mù 100%)**. *(Lưu ý: `2020–2024` đã được quan sát cho cả 2 nhánh trên nên mọi kết luận thật sự cuối cùng đều phải qua holdout `2025+`.)*
