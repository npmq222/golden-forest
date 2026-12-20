# Feature v2, tick micro, composite mới và CV trên tick thật (2015–2019, không phải trial)

Ngày 2026-12-20. Toàn bộ vẫn **chỉ trong 2015–2019** (0 dòng OOS 2020–2024, 0 dòng holdout 2025+, chưa ghi dòng nào vào `research/trials.jsonl`).

---

## 1. Dữ liệu mới đã tải (đã duyệt mục A)

- **31 mã nến phút Dukascopy (`2011–2024`, cắt chặt `<= 2024-12`):** `3.998` symbol-tháng, `242.752` file, **`1,67 GB`** raw (ước tính phí S3 khoảng **~\$0,25**, dưới mức duyệt \$0,40). Manifest: `research/manifests/dukascopy_m1.jsonl`.
  - Đã xác minh hệ số chia giá (`POINT`) thực tế (`COPPERCMDUSD` và `GASCMDUSD` = `10_000`; `AAPL/NVDA/AMZN/MSFT` **không chỉnh split**).
  - **Bỏ qua `J10YRTRJPY`:** đứng im ở `150,328` (`0/1440` phút có quote, `1888` byte) từ 2019–2024.
  - Mốc bắt đầu đáng lưu ý: `COPPER` `2012-03`, `USDCNH` `2012-06`, `GAS` `2012-08`, `AUSIDXAUD` `2013-01`, `BUNDTREUR` `2016-05`, `XLK/XLE` `2017-11`, `UKGILTTRGBP` `2017-12`, `IEFUSUSD` `2018-02`.
- **5 chuỗi FRED nhóm 12 (`2008–2024`, cắt chặt trước holdout):** `fred_t5yie`, `fred_t10yie` (`4.252` dòng), `fred_nfci`, `fred_stlfsi4` (`886` dòng thứ Sáu), `fred_usepuindxd` (`6.208` dòng). **Bỏ qua `BAMLH0A0HYM2`** (trên FRED chỉ có cửa sổ trượt 3 năm từ `2023-12-19`).

---

## 2. Sửa lỗi hệ thống trước khi chạy CV v2 (43/43 test pass)

1. **Bug nghiêm trọng trong `src/goldenforest/backtest.py` (dòng 74–81):** trước đây `ref` (tâm đặt TP/SL) và `cost` lấy tại **`t = T` (`09:30`)** thay vì **`dec` (`09:35`)** → với cú mở phiên chạy mạnh, TP nằm sát (hoặc **dưới**) giá vào lệnh, gây lỗ ảo `−0,4..−0,6 R` cho mọi chiến lược tiếp diễn. Đã sửa neo tại `dec` và thêm test hồi quy (`tests/test_backtest.py`).
2. **Toàn bộ bug từ Red-Team Audit trong `src/goldenforest/features.py`:** sửa DST `C_london`/`st_eur_*` (`Europe/London 08:00`), `C_tokyo` mất thứ Hai (+1.050 dòng!), `st_asia_ret` fallback, `prev_us_close` lấy mốc `16:00 NY` gần nhất `<= T`, `ms_impact_corr_48` dùng mask chung (`[-1, 1]`), `xm_resid_sp_r60` dùng `corr_sp_5d`, loại S&P khỏi `risk_basket`, lọc `scheduled == True` cho FOMC, sửa `ev_d_flips`, chia `√gap_min` cho `ev_sig60`, thêm `tolerance`, giữ `cost_spr_d`/`cost_entry`, và thêm nền chuẩn hoá nhân quả **`slot20`** (`slot_vol_20`, `slot_abs_d_20`, `y_raw_slot`, `y_cont_slot`).
3. **Bộ thư viện ML:** đã cài `scikit-learn 1.10.0`, `lightgbm 4.7.0`, `xgboost 3.4.1` (cập nhật `[project.optional-dependencies] ml`).

---

## 3. Feature v2 đã dựng (`data/derived/features_v2_2015_2019.parquet`)

Tổng: **`45.376` dòng × `333` feature** (`features.py` `276` + `build_tick_micro.py` `35` + `factors.py` `22` composite mới).

### A. IC của 35 feature tick mới (`US_IDX | C_us_open | y_cont_slot`, 0 bẫy `ev_sig60`)
**9/10 top feature đều cùng dấu 5/5 năm (2015–2019):**
- `tk_d_adv_frac` **−0,0855** (`[-0,106, -0,048]`)
- `tk_d_underwater_tw` **−0,0831** (`[-0,125, -0,044]`)
- `tk_d_adverse_ext_slot` **−0,0766** (`[-0,121, -0,056]`)
- `tk_d_er_5s` **+0,0754** (`[+0,034, +0,117]`)
- `tk_pre_rate_ramp` **+0,0526** (`[+0,024, +0,088]`, biết trước `09:30`!)
- `tk_pre_rv_coil` **+0,0477** (`[+0,028, +0,082]`)
- `tk_break_hold_tw_d` **+0,0460** (`[+0,018, +0,068]`)
- `tk_burstiness_d` **+0,0390** (`[+0,001, +0,069]`)

Ghi chú trái dấu: trên `US_IDX | B_shock`, `tk_d_er_5s` lại **âm 5/5 năm (−0,0250)** → không gộp `C_us_open` với `B_shock`.

### B. IC của 22 composite mới (`factors.py`, hầu hết `max |ρ| < 0,72` so với bộ cũ)
- **`US_IDX | C_us_open | y_cont_slot`:** `xm2_sov_rates_eq_r60__al` **−0,0791** (2/2 năm), `xm2_vxx_vs_sp_rd__al` **+0,0669** (3/3 năm), `xm_risk_fx_div_sp_rd__al` **−0,0569** (4/5 năm), **`cal_eom_signed_flow__al` −0,0481 (5/5 năm âm!)**.
- **`FX_GOLD | C_us_open | y_cont_slot`:** **`dy_real_y10_chg5d` −0,0470 (5/5 năm âm!)**, `xm2_gdx_vs_xau_rd` −0,0426 (3/3 năm âm).
- **`ALL | A_all | y_cont_slot`:** `ev_d_gap_fill_frac` (cơ bản v2) **+0,0641 (5/5 dương)**, `xm2_vxx_vs_sp_rd` **−0,0668 (3/3 âm)**, `cal_eom_signed_flow__al` −0,0418 (4/5 âm).
- **`ALL | B_shock | y_cont_slot`:** `st_vr_5_60m` +0,0318 (5/5 dương), `xm_brent_wti_r1d__al` **+0,0239 (5/5 dương)**.

---

## 4. CV có purge 2015–2019 **TRÊN TICK THẬT** (`scripts/cv_ml_2015_2019.py`)

Khớp lệnh bằng `fill.py` (`ref = dec`, `R = slot_vol_20`, trễ 1s, phí 37,5/M chỉ số / 25/M FX, cả chiều tiếp diễn lẫn đảo chiều đều trả đủ spread + phí). Trọng số train: `1 / N_cluster(5m)`. Tách riêng `US_IDX` (`USA500/USATECH/USA30`, `16.257` lệnh hợp lệ) vs `FX_GOLD`. `Sharpe` = danh mục đều 3 mã (tính cả ngày không lệnh = `0`).

### Top mô hình `US_IDX | C_us_open` (cả 2018 & 2019 đều dương `IC` và `q80 R`)

| Tập feature (#) | Model | IC 2018 | IC 2019 | `q80` R 18 | `q80` R 19 | `q80` Sharpe TB | `q70` Sharpe TB | `tp2sl1` R TB | `f20` R TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F_ev_plus_tk` (48)** | **`rf` (5s)** | **+0,095** | **+0,079** | **+0,462 R** | **+0,236 R** | **+1,98** | +1,25 | +0,152 R | −0,034 R |
| **`F_ev_clean` (18)** | **`xgb` (5s)** | **+0,060** | **+0,075** | **+0,374 R** | **+0,281 R** | **+1,92** | +0,80 | +0,161 R | +0,028 R |
| **`F_ev_tk_t1` (72)** | **`ridge_z`** | **+0,079** | **+0,104** | **+0,265 R** | **+0,233 R** | **+1,65** | +0,82 | +0,115 R | +0,022 R |
| `F_ev_clean` (18) | `rf` (5s) | +0,075 | +0,055 | +0,340 R | +0,191 R | +1,62 | +1,28 | +0,128 R | −0,060 R |
| `F_ev_plus_tk` (48) | `ridge_z` | +0,114 | +0,082 | +0,259 R | +0,144 R | +1,33 | +0,87 | +0,067 R | +0,048 R |
| `F_ev_clean` (18) | `ridge_z` | +0,061 | +0,085 | +0,218 R | +0,266 R | +1,24 | +0,79 | +0,122 R | +0,040 R |
| `F_ev_clean` (18) | `lgb` (5s) | +0,054 | +0,048 | +0,148 R | +0,206 R | +1,04 | +0,59 | +0,074 R | −0,036 R |

### Từng mã riêng lẻ (`time60`, real ticks)
- **`F_ev_plus_tk | rf`:** `USA30` **+0,584 R (`sh +2,81`) / +0,439 R (`sh +1,80`)**; `USATECH` **+0,403 R (`+0,91`) / +0,237 R (`+0,94`)**; `USA500` +0,273 R (`+0,90`) / −0,073 R (`−0,39`).
- **`F_ev_clean | xgb`:** `USA30` **+0,701 R (`sh +3,12`) / +0,459 R (`sh +1,62`)**; `USATECH` −0,118 R / +0,284 R (`+1,24`); `USA500` +0,422 R (`+1,29`) / +0,030 R (`+0,17`).
- **`F_ev_tk_t1 | ridge_z` (`a=1e6 / 1e7`, không chạm biên!):** `USA30` **+0,590 R (`+2,32`) / +0,195 R (`+1,07`)**; `USATECH` +0,054 R (`+0,20`) / **+0,351 R (`+1,99`)**; `USA500` −0,050 R / +0,136 R (`+0,86`).

### Tách chiều **Long vs Short** & so baseline `B1/B2/B4` (trên 2018–2019)
- Nền `2018`: `B1` +0,045 R, `B2` −0,228 R, `B4_L` −0,081 R, `B4_S` −0,102 R.
- Nền `2019` (năm S&P tăng ~30%): `B1` −0,128 R, `B2` −0,060 R, `B4_L` −0,011 R, **`B4_S` −0,177 R**.
- `F_ev_plus_tk | rf`:
  - 2018 (`n=87`): Long `+0,245 R (n=42)`, **Short `+0,665 R (n=45)`**.
  - 2019 (`n=171`): Long `−0,084 R (n=46)`, **Short `+0,354 R (n=125)`** (vượt `B4_S` tới **+0,53 R**!).
- `F_ev_clean | xgb`:
  - 2018 (`n=93`): Long `+0,219 R (n=48)`, **Short `+0,540 R (n=45)`**.
  - 2019 (`n=138`): Long `+0,010 R (n=43)`, **Short `+0,404 R (n=95)`**.
- `F_ev_tk_t1 | ridge_z`:
  - 2018 (`n=109`): Long `−0,139 R (n=30)`, **Short `+0,419 R (n=79)`**.
  - 2019 (`n=238`): Long **`+0,284 R (n=86)`**, **Short `+0,203 R (n=152)`**.

### Ablation `xm2_*` Tier-2 (`train 2017–2018 → val 2019`, `US_IDX | C_us_open`)
- `no_xm2`: `xgb` IC +0,067 (`+0,461 R`, `sh +2,27`), `rf` IC +0,087 (`sh +1,56`), `ridge_z` IC +0,074 (`sh +1,52`).
- `ev_tk_xm2`: **`ridge_z` IC tăng lên +0,100 (`sh +1,72`)**, `rf` IC +0,094 (`sh +1,21`), `xgb` giảm (`sh −0,39`) do chỉ có 2 năm train.

### Họ khác (tóm tắt)
- **`time60` thắng áp đảo `tp2sl1` và `tp1sl1`** trên cả 3 chỉ số Mỹ (TP đối xứng cắt mất ngày trend mở phiên).
- **`US_IDX | A_all`:** `F_full_core | ridge_z` IC +0,086 / +0,157 (`f20_R = +0,584 R`), `lgb` `c80_sh = +0,61` — tín hiệu đảo chiều có triển vọng nhưng số ngày độc lập nhỏ, cần kiểm kỹ.
- **`FX_GOLD`:** `C_us_open` yếu theo chiều tiếp diễn (`sh +0,16..+0,35`), nhưng **`f20` fade dương (`+0,08..+0,13 R`)** và `A_all` fade **`+0,25..+0,35 R`** — ngược hẳn chỉ số Mỹ.
- **`B_shock`:** vẫn yếu ở `d=5, H=60` trên cả hai nhóm.

---

## 5. Thận trọng & bước tiếp theo

- **Cảnh báo cỡ mẫu:** `q80` trên `C_us_open` chỉ có `~30–60` ngày độc lập/năm (`n=87..238` gộp 3 chỉ số tương quan) → cần thận trọng với phương sai. `SHORT` (bán theo cú mở phiên giảm sạch) đang nổi bật hơn `LONG` ở cả 2018 lẫn 2019.
- **Chưa kiểm (nên làm TRƯỚC khi mở OOS 2020–2024):**
  1. Quét có kiểm soát `d ∈ {1, 5, 15}` và `H ∈ {30, 60, 120, 240}` (kèm TP rộng/không TP, trailing, và kiểm nhạy `tick = 0,1/0,5/1,0`, phí `< $5k = 52,5/M`) trên 2015–2019 — ưu tiên **Colab** nếu quét lưới lớn / nhiều seed / `symside` / `meta_xgb`.
  2. Thử tách **Short vs Long** riêng và kiểm chứng **cơ chế vì sao `SHORT` mạnh hơn `LONG`** ở `C_us_open`.
  3. **Sẵn sàng đóng băng 1–3 cấu hình gọn (`C_us_open | US_IDX`, ưu tiên `USA30`/`USATECH`) để chạy trial OOS 2020–2024 đầu tiên** ghi vào `research/trials.jsonl`.
