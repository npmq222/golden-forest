# Đào sâu, Clustered MDA & Tuning chống overfit (`2015–2019`, chưa phải trial)

Ngày 2026-12-20. Toàn bộ thực hiện **chỉ trên `2015–2019`** (0 dòng OOS `2020–2024`, 0 dòng holdout `2025+`, chưa ghi `research/trials.jsonl`). Scripts mới: `scripts/{screen_all_families,explore_new_anchors,mda,tune}_2015_2019.py`.

---

## 1. Quét rộng 300 cấu hình & mốc giờ mới (tick thật `2015–2019`)

### Đã loại sạch (không hiệu quả sau chi phí)
- **`Gao 15:30 / 15:00 → 15:58 NY`** trên `US_IDX`: âm toàn bộ cả continue lẫn fade (`cost_R = 0,14–0,17`).
- **`NY 10:00 option cut`** trên `FX_GOLD`: âm toàn bộ (`cost_R ~ 0,10`).
- **`US_OPEN_CLOSE` (`09:35 → 15:58 NY`)**: baseline yếu hơn `H=240` (`USATECH +0,39`, `USA30 −0,36`, `USA500 −0,43`).
- **`XAUUSD | C_tokyo | signed` (`IC = +0,134`, `5/5`)**: Clustered MDA giải mã `~75%` IC đến từ mean-reversion qua đêm (`st_prev_clv/ib_lvl_*` `+0,051`, `st_dist_day_high/vwap` `+0,042`), bị spread mở phiên Tokyo ăn hết ở `H=60` (`L = −4,29, S = −2,67`).

### Phát hiện mới đáng ghi nhận (tick thật, 0 ML)
- **Cao nguyên fade tin định kỳ `FX | A_ALL` (`d ∈ {5, 15} × H ∈ {30..240}`, `d=1` âm):**
  - `USDJPY A_ALL_d5_H30` fade `+0,81` (`d5_H60 +0,55`, `d5_H240 +0,43`); `EURUSD A_ALL_d15_H30` fade **`+0,64` (`5/5` năm dương)**.
  - Bóc tách sự kiện: **`EURUSD nfp d5_H30`** fade `+7,66 bp` (`+1,03R`, `5/5`, `n=55`); **`ECB`**: statement `d5_H30` tiếp diễn `5/5` năm trên `EURUSD` (`fade` `−0,9..−9,0 bp`), còn `ecb_presser` (`+45m` sau) đảo chiều **`5/5` năm trên `USDJPY` (`+4,67 bp`) và `4/5` trên `EURUSD` (`d5_H60 +12,04 bp`)**.
  - **Bắt lỗi trùng lịch quan trọng:** `115/164` `ecb_presser` rơi đúng phút `08:30 NY` của `jobless_claims`. Bỏ ngày ECB ra, `EURUSD jobless_claims` tụt **`+1,02 bp (5/5)` → `+0,37 bp (3/5)`**; `USDJPY` tụt `+0,06 → −0,51 bp`.
- **`USDJPY Nakane 09:55 JST (H=120)` Gotobi:** đúng lý thuyết (`gotobi=1`: `+1,07 bp` vs `gotobi=0`: `−0,50 bp`). **`WMR 16:00 London`:** dương yếu (`+0,28..+0,30`).
- **`DEUIDXEUR | C_us_open` (xác nhận độc lập trên chỉ số châu Âu, không dùng tick micro):** `sh_hi = +0,72` (`5/5` năm dương `[+0,65,+1,80,+0,05,+0,84,+0,24]`) khi `B1 = −0,58`.

---

## 2. Clustered MDA (hoán vị theo cụm ngày, 5 năm LOYO, Ridge + RF)

- **`US_IDX | C_us_open | H=240` (base LOYO IC: Ridge `+0,105`, RF `+0,113`, `5/5`):**
  1. `ev_d_abs_sig` (+5: `tk_d_er_5s`, `ev_d_eff`, `ev_d_z`, `ev_d_retrace`, `tk_d_r2_lin`): Ridge `+0,0216` (`4/5`) | RF `+0,0154` (`4/5`)
  2. `ev_d_adverse_ext_sig` (+5: `ev_d_adv_slot`, `tk_d_adverse_ext_slot`, `tk_d_underwater_tw`...): Ridge `+0,0171` (`4/5`) | RF `+0,0243` (`4/5`)
  3. **`xm_cu_au_r1d` (Đồng/Vàng 24h):** Ridge **`+0,0080` (`5/5`)** | RF **`+0,0086` (`5/5`)** (`H=120`: `+0,0095` `5/5`)
  4. **`xm_brent_wti_r1d`:** Ridge **`+0,0042` (`5/5`)** | RF **`+0,0074` (`5/5`)** *(lặp lại `5/5` trên `DEUIDXEUR`!)*
  5. `st_gap_atr20` (`4–5/5`), `-xm_au_ag_r60` (`5/5`), `-dy_epu_z` (`4–5/5`).
- **`EURUSD / USDJPY | A_all | H=60`:** cụm số 1 là **`ev_ny_hour(+7)`** (tách `07:45 ECB` tiếp diễn vs `08:30 NFP/presser/claims` fade), cộng `-st_prev_range_atr20` (`5/5` âm), `-dy_vix_chg5d` (`4/5`), `-ev_d_flips` (`5/5` âm), `st_dist_day_high` (`USDJPY`), `cal_opex` (`5/5` dương).

---

## 3. Tuning chống overfit & Red-Team Nested CV (điểm bước ngoặt!)

### Bắt sống MDA selection bias trên `FX | A_all`
- Trong `tune_2015_2019.py`, chọn `19` cột `F_mda_fx` từ MDA 5 năm cho **`+2,66`** (`[+2,1,+2,9,+3,3,+2,2,+3,3]`), trong khi `F_core` chưa lọc chỉ đạt `+1,08`.
- **Kiểm tra Strictly Nested CV (chọn feature CHẶT chỉ trong train fold, 0 liếc `val_yr`):**
  - `FX | A_all (pool=core_295)`: `Top10/15/25` **sụp về `−0,91 .. +0,17`** (`ALL`: `+0,10 .. +0,44`).
  - *Kết luận:* **`+2,66` trên `FX | A_all` chủ yếu là leakage chọn feature từ MDA (`~75%`) — KHÔNG dùng để quyết định mở trial.**

### Phát hiện THẬT vượt đứng mọi red-team: `US_IDX | C_us_open | d=5, H=240 | BOTH` (`q80` tiếp diễn + `q20` fade)
Thêm chiều **`q20` fade** (*mở phiên 5m bẩn/hồi ngược → fade*) đồng thời khắc phục cả **năm `2015–2017` âm** lẫn **lệch `B1` năm `2018`** (tick thật đủ 5 năm `2015–2019`, **`B1 = −0,44`, `B2 = −1,26`**):

| Cấu hình (**0 MDA peek!**) | `IC` (`pos/5`) | `sh_hi` | `sh_lo` | **`sh_both`** | `clip3` | `raw-bps` | `rr120` | Single-sym `U30/NQ/SP` | Shuffle 100× `NULL` (`p_emp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `H=60 ALL-64 RankIC` (`0` HP) | — | — | — | `−0,16` | `−0,22` | `−0,04` | `−0,13` | `−0,19 / −0,22 / +0,20` | `−0,85` (`0,1485`) |
| `H=120 ALL-64 RankIC` (`0` HP) | — | — | — | **`+1,12`** | `+1,14` | `+1,18` | `+0,97` | `+1,19 / +0,96 / +0,20` | `−0,75` (`0,0099`) |
| **`H=240 ALL-64 RankIC` (`0` HP)** | **`+0,109` (5/5)** | `+0,90` | **`+1,28`** | **`+1,58`** `[+0,6,+1,2,+1,8,+3,0,+1,5]` | **`+1,72`** | **`+1,44`** | **`+1,52`** | **`+1,68 / +0,76 / +0,89`** | **`−0,59` max `+1,15` (`0,0099`)** |
| **`H=240 ALL-64 RF(d=3, leaf=60)`** | **`+0,115` (5/5)** | **`+1,53`** | **`+1,02`** | **`+1,84`** `[+0,1,+1,6,+2,5,+3,1,+1,8]` | **`+1,80`** | **`+1,51`** | **`+1,65`** | **`+1,52 / +1,09 / +1,38`** | — |
| `H=240 Nested-Top12 Ridge(1e4)` | `+0,096` (5/5) | `+1,24` | `+0,69` | **`+1,36`** (`5/5`) | — | — | — | — | **`−0,52` max `+0,81` (`0,0099`)** |
| `H=240 F_dom_10 RankIC(0,03)` | `+0,116` (5/5) | `+1,40` | `+0,99` | **`+1,68`** (`5/5`) | `+1,52` | `+1,34` | `+1,51` | `+1,34 / +1,04 / +1,45` | — |

*(Tham khảo không tính quyết định: `F_mda_12 | RankIC` đạt `sh_both = +1,97`, `sh_clip3 = +2,00`, `sh_bps = +1,81` — cao hơn bản zero-peek `+0,3..+0,4` do chọn feature trên 5 năm; TB toàn bộ `76` cấu hình `Track 1 both`: **`sh_both = +1,374`, median `+1,478`**.)*

### Lưu ý thẳng trước khi mở OOS `2020–2024`
- **Ưu điểm rất rõ:** `both` trên `ALL-64` **không** có MDA peek, **không** cần tinh chỉnh tham số (`RankIC`), dương `5/5` năm cả trên 2015–2017 (`B1 < −1`), `raw-bps` / `clip3` / `rolling-120d` gần như không suy giảm, và **`0/100` shuffle theo cụm ngày** đạt tới thực tế (`+3,2..+3,6 SD` trên `NULL = −0,59..−0,52`).
- **Điểm yếu cần chấp nhận:** single-symbol trên `2015–2019` vẫn là **`+0,76 .. +1,68`** (chưa qua cổng `SR > 2` của `PLAN.md §5.3` trên 2015–2019); hiệu suất `2020–2024` phụ thuộc liệu COVID `2020` / bear `2022` / AI bull `2023–2024` có giữ được động lực mở phiên hay không.
