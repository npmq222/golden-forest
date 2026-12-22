# Kiểm định parity `M1`/tick & Stress test danh mục 5 nhánh trực giao (`2015–2019`)

**Phạm vi:** Chỉ miền tune **`2015–2019`** (tuyệt đối **không** đọc OOS `2020–2024`, **không** đọc holdout `2025+`, **không** ghi `research/trials.jsonl`).  
**Mã nguồn & test:** [`src/goldenforest/daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/daily_panel.py), [`tests/test_daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_daily_panel.py), [`scripts/explore_portfolio_sleeves_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_portfolio_sleeves_2015_2019.py).  
**Kiểm định kỹ thuật:** `pytest -q` pass **`60/60`**.  
**CSV kết quả (`75` dòng nhánh):** `data/derived/explore_portfolio_sleeves_2015_2019.csv` (không commit).

---

## 1. Check 0 — Parity `M1 bid/ask` vs tick thật `fill.py` (6 mã có tick, `2015–2019`)

| H | `n` | Pearson `corr` | `mean(m1 - tick)` | `med\|diff\|` | `m1 no_data` |
|---|---:|---:|---:|---:|---:|
| `H1d` | `7.238` | **`0,999899`** | **`+0,00068 R`** | `0,00318 R` | `4 / 7.242 (0,06%)` |
| `H2d` | `7.235` | **`0,999951`** | **`+0,00048 R`** | `0,00225 R` | `7 / 7.242 (0,10%)` |
| `H5d` | `7.228` | **`0,999981`** | **`+0,00030 R`** | `0,00143 R` | `14 / 7.242 (0,19%)` |

**Kết luận Check 0:** Ở horizon đa ngày (`H1d–H5d`), khớp lệnh `M1 bid/ask` trùng gần như tuyệt đối với tick thật `fill.py` (`corr ≥ 0,99990`, lệch trung bình `< 0,0007 R`).

---

## 2. Kết quả từng nhánh (`2017–2019`, `exp_quarterly` có purge, 1 vị thế/mã)

| Nhánh (`n_ev` / số mã) | Mode | Model tốt nhất / `RankIC` | IC `[17,18,19]` (gap) | `n` | **`sh (0 / 1 / 2×)`** | `p (0 / 1×)` | `yr_sh (0×)` | `noTop3` |
|---|---|---|---|---:|---:|---:|---|---:|
| **`S1_FX_TICK_H2d`** (`1.447` / 2) | `B80` | **`LGB_Huber`** | **`+0,0574 [+0,065,+0,075,+0,074]`** `(+0,461)` | `278` | **`+0,96 / +0,79 / +0,62`** | **`0,049 / 0,092`** | `[+1,73,+1,63,-0,42]` | `+0,67` |
| `S1_FX_TICK_H2d` | `B80` | **`MLP_RG`** | **`+0,0515 [+0,026,+0,048,+0,083]`** `(+0,369)` | `297` | **`+0,90 / +0,72 / +0,53`** | `0,061 / 0,120` | `[+1,01,+0,62,+1,07]` | `+0,58` |
| `S1_FX_TICK_H2d` | `B80` | `RankIC` *(0 HP)* | **`+0,0680 [+0,034,+0,054,+0,124]`** `(+0,057)` | `274` | **`+0,80 / +0,59 / +0,37`** | `0,093 / 0,176` | `[+0,55,+0,23,+1,57]` | `+0,47` |
| **`S2_US_MACRO_TICK_H1d`** (`802` / 3) | `B80` | **`RankIC`** *(0 HP)* | **`+0,1359 [+0,114,+0,157,+0,107]`** `(+0,213)` | `266` | **`+1,07 / +0,98 / +0,88`** | **`0,037 / 0,060`** | `[+0,87,+1,88,-0,11]` | **`+0,65`** |
| `S2_US_MACRO_TICK_H1d` | `B80` | `Ridge_1e4` | **`+0,1399 [+0,118,+0,093,+0,138]`** `(+0,239)` | `298` | `+0,60 / +0,52 / +0,43` | `0,143 / 0,178` | `[+1,24,+0,48,+0,59]` | `+0,11` |
| **`S1_FX_G10_H2d_XS2`** (`7.239` / 10) | `XS2` | **`MLP_RG`** | **`+0,0286 [+0,007,+0,034,+0,049]`** `(+0,286)` | `2.896` | **`+0,90 / +0,31 / -0,28`** | **`0,052 / 0,286`** | **`[+0,23,+1,05,+1,42]`** | **`+0,69`** |
| `S1_FX_G10_H2d_B80` (`7.239` / 10) | `B80` | `RankIC` / `MLP_RG` | `+0,0143` / `+0,0286` | `1.908` / `1.779` | `-0,40` / `+0,21` *(0×)* | `0,755` / `0,322` | — | — |
| `S1b_FX_G10_H5d_B80` (`7.239` / 10) | `B80` | `ens_4` / `RankIC` | `+0,0254` / `+0,0389` | `901` / `867` | `+0,42/-0,08` / `+0,32/-0,20` | `0,235` / `0,302` | — | — |
| `S2_EQ_GLOB_MAC_H1d` (`1.986` / 8) | `B80` | `ens_4` / `RankIC` | `+0,0935` / `+0,0963` | `677` / `680` | `+0,35/+0,23` / `+0,31/+0,21` | `0,281` / `0,317` | — | — |
| `S4_US_H1d_noWk` (`2.186` / 3) | `B80` | `Ridge_1e4` / `LGB` | `+0,0194` / `+0,0110` | `406` / `484` | `+0,59/+0,51` / `+0,47/+0,38` | `0,160` / `0,204` | `[-0,10,+0,26,+1,70]` | `+0,11` |
| `S3_FX_TICK_MAC_FADE_H1d` *(loại)* | `B80` | `RankIC` / `ens_4` | `-0,1054` / `-0,1281` | `147` / `151` | **`-1,27` / `-1,56`** | `0,986 / 0,995` | `[+0,57,-1,47,-2,62]` | `-1,70` |
| `S3_FX_G10_MAC_FADE_H1d/H2d` *(loại)* | `B80` | `RankIC` / `MLP` | `-0,0124` / `+0,0275` (`H2d MLP +0,58`) | `848` / `773` | `-0,24` / `+0,58 (H2d)` | `0,645` / `0,153` | — | — |
| `S4_EQ_GLOB_H1d_noWk_XS2` *(loại)* | `XS2` | `RankIC` / `ens_4` | `+0,0260` / `+0,0155` | `2.308` | **`-2,86` / `-2,82`** | `1,000` | — | — |
| `S5_CMD5_H2d/H5d` *(loại)* | `B80/XS1` | `RankIC` / `ens_4` | `-0,0568..-0,0772` | `439..1.428` | **`-1,14..-2,85`** | `0,973..1,000` | — | — |

### Yếu tố dẫn dắt (Top train-IC drivers, `12/12` fold cùng dấu!)
- **`S2_US_MACRO_TICK_H1d`:** `ev_ret_5m_z (+0,134)`, `reg_vrp_vix_rv20 (+0,125)`, `dy_st_ac1_20d (-0,124)`, `cal_d_has_major_macro_next1d (-0,123)`, `ev_is_ppi (+0,105)`, `ev_is_retail_sales (-0,105)`, `ev_abs_5m_z (+0,080)`, `ev_retrace_5m (-0,078)`. *(Rất có ý nghĩa kinh tế: cờ `ev_is_ppi` vs `ev_is_retail_sales` giúp `RankIC` nhảy từ `+0,89 → +1,07`!)*
- **`S1_FX_G10_H2d`:** `reg_corr20d_sp_y10 (+0,043)`, `reg_epu_z (-0,032)`, `dy_st_ac1_20d (+0,031)`, `dy_st_mom_2d (+0,026)`, `cal_d_dow_cos (+0,026)`, `reg_vxn_vix_ratio (+0,026)`, `xm_d_cu_au_5d (+0,026)`, `dy_st_dd_high_20d (+0,022)`.

---

## 3. Tương quan giữa các nhánh & Kết quả ghép danh mục ngây thơ

**Ma trận tương quan lợi nhuận ngày (`2017–2019`, `swap=0×`):** Các nhánh thực sự **trực giao hoàn toàn** (`-0,11 .. +0,09` trên cả Portfolio A lẫn B!).

| Danh mục (chưa lọc bỏ nhánh thua) | Model | Weight | `sh (0 / 1 / 2×)` | `noTop3 (0×)` | `yr_sh (0×)` | `p_sign (0×)` | `blkShuf100 p_emp (0×)` |
|---|---|---|---|---:|---|---:|---:|
| **Portfolio A** (4 nhánh tick: `S1+S2+S3+S4`) | **`RankIC`** | `EW` | **`+0,55 / +0,35 / +0,16`** | `+0,12` | `[+0,16,+1,28,-0,13]` | `0,191` | `0,158` *(null `+0,00`, max `+1,56`)* |
| Portfolio A (4 nhánh tick) | `LGB_Huber` | `EW` | `+0,19 / -0,03 / -0,24` | `-0,08` | `[+1,33,+0,05,-0,64]` | `0,379` | `0,386` |
| Portfolio A (4 nhánh tick) | `MLP_RG` | `InvVol120d` | `+0,01 / -0,17 / -0,36` | `-0,38` | `[+0,31,+0,18,-0,43]` | `0,482` | `0,564` |
| Portfolio A (4 nhánh tick) | `ens_4` | `EW` | `-0,29 / -0,49 / -0,68` | `-0,69` | `[-0,08,-0,15,-0,71]` | `0,688` | `0,733` |
| Portfolio B (5 nhánh 23 mã, `B80`) | `RankIC` | `EW` | `-0,55 / -0,95 / -1,36` | `-0,91` | `[+0,91,-0,62,-1,62]` | `0,818` | `0,812` |
| Portfolio B-XS (5 nhánh 23 mã, `XS`) | `RankIC` | `EW` | `-1,54 / -2,18 / -2,82` | `-2,33` | `[-1,71,-1,35,-1,79]` | `0,997` | `1,000` |
| Portfolio B-4 (4 nhánh, bỏ `CMD5`) | `RankIC` | `EW` | `+0,04 / -0,33 / -0,69` | `-0,32` | `[+0,91,-0,07,-0,49]` | `0,453` | `0,465` |

---

## 4. Kết luận thẳng thắn

1. **Ba nhánh mở rộng gây kéo sụp danh mục đã bị vạch mặt rõ ràng:**
   - `S3_FX_MAC_FADE` (`-1,27..-1,56`), `S5_CMD5` (`-1,14..-2,85`), `S4_EQ_GLOB_H1d_noWk_XS2` (`-2,86`).
   - Thêm chỉ số Âu/Á (`DEUIDX/GBRIDX/JPNIDX/AUSIDX`) làm loãng tín hiệu tin **Mỹ** của `S2_US_MACRO_TICK_H1d` (`+1,07 → +0,31`).
2. **Chỉ còn 2 nhánh cốt lõi thực sự đứng vững trên tick thật (`corr = -0,06`, đều `p < 0,05` ở `0×`):**
   - **`S2_US_MACRO_TICK_H1d | RankIC` (`0` HP):** **`sh = +1,07 / +0,98 / +0,88`**, `p = 0,037 / 0,060`, `noTop3 = +0,65`.
   - **`S1_FX_TICK_H2d`:** **`LGB +0,96/+0,79/+0,62 (p=0,049)`**, **`MLP +0,90/+0,72/+0,53 (3/3 năm dương)`**, **`RankIC +0,80/+0,59/+0,37`**.
   - *(Cộng thêm 1 nhánh phụ cross-sectional futures-style: **`S1_FX_G10_H2d_XS2 | MLP_RG`**: `n=2.896`, **`+0,90 / +0,31`, `p=0,052`, `yr=[+0,23,+1,05,+1,42]`**, bị swap CFD ăn nặng vì quay vòng 4 chân FX/ngày.)*
3. **Ước tính trung thực so với cổng `Sharpe OOS > 2,0`:** Hai nhánh trực giao `S1 (+0,80..+0,96)` và `S2 (+1,07)` khi ghép đều chỉ đạt **~`+1,15..+1,35`** (vẫn dưới `2,0`). Để chạm `> 2,0` thực sự lành mạnh, cần **2–3 nhánh dương mới trực giao** HOẶC kiểm chứng sớm xem `S1` & `S2` có sống thật qua `2020–2024` trước khi bỏ thêm công đào sâu `2015–2019`.
