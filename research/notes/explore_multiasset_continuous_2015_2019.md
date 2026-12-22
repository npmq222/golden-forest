# Thí nghiệm đa tài sản với Simulator Tái Cân Bằng Liên Tục (`Δpos_t`, 49 mã sạch, `2015–2019`)

- **Phạm vi:** **CHỈ miền phát triển `2015–2019`** (warm-up `2011–2014`, cắt cứng `ts_ms < 2020-01-01`).
- **Bảo mật dữ liệu:** **0** lần đọc OOS `2020–2024`, **0** lần đọc holdout `2025+`, **0** ghi vào `research/trials.jsonl`, chi phí dữ liệu `\$0`.
- **Mã nguồn & kiểm thử:**
  - [`src/goldenforest/continuous_sim.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/continuous_sim.py) (`49` mã sạch; loại trước 5 mã lỗi chia tách `VXX/AAPL/AMZN/MSFT/NVDA`).
  - [`tests/test_continuous_sim.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_continuous_sim.py) — đối chiếu vòng lặp tham chiếu độc lập `< 1e-12`, kiểm tra zero-lookahead, buffer bất biến, financing & holdout guard. **`pytest -q`: `94/94` pass**.
  - [`scripts/explore_multiasset_continuous_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_multiasset_continuous_2015_2019.py) — CSV kết quả `238` dòng lưu tại `data/derived/explore_multiasset_continuous_2015_2019.csv` (không commit).

---

## 1. Check 0 — Parity & Kiểm toán dữ liệu / chi phí CFD (`2015–2019`)

- **Parity liên tục vs rời rạc `M1 bid/ask`:**
  - `EURUSD`: `1d` (`n=606`): **`corr = 0,999999`**, `mean|diff| = 0,374 bp` · `5d` (`n=119`): **`corr = 0,999958`**, `mean|diff| = 0,793 bp`.
  - `USA500IDXUSD`: `1d` (`n=602`): **`corr = 0,999977`**, `mean|diff| = 1,336 bp` · `5d` (`n=118`): **`corr = 0,999932`**, `mean|diff| = 1,925 bp`.
- **Kiểm tra chia tách:** **0** bước nhảy lỗi `|r_1d| > 20%` trên 49 mã sạch (chỉ có 6 phiên biến động thật của `GASCMDUSD` và `BTCUSD`).
- **Phát hiện bẫy spread ngoài giờ trên Trái phiếu Dukascopy (`15:55 NY`):**
  - **Sạch:** `BUNDTREUR` (`med 2,07 bp, max 2,8 bp`), `TLTUSUSD` (`med 2,78 bp, max 5,8 bp`), `IEFUSUSD` (`med 3,29 bp, max 4,5 bp`).
  - **Lỗi thanh khoản ngoài giờ (đã loại khi đánh giá `BONDS_CLEAN3`):** `UKGILTTRGBP` (`p90 = 162,8 bp, max 214,7 bp`), `USTBONDTRUSD` (`p90 = 117,6 bp, max 2.138,7 bp`).
- **Gánh nặng phí & financing theo lớp tài sản (`T2_MED`, mục tiêu `10%` vol/năm, 3 chế độ phí `fut_0x / cfd_mkp / cfd_real`):**
  - `EQ_11`: spread `2,84 bp`, cost `d0→d25: 0,38%→0,21%`, financing `mkp/real = +1,88% / +2,38%` (tương tự `BH_EQ11`: `0x=+0,48 → mkp=+0,25 → real=+0,15`).
  - `CMD_6`: spread `15,35 bp`, cost `d10 = 0,62%`, financing `+0,82% / +1,07%`.
  - `FX_G10_11`: spread `0,87 bp`, cost `d10 = 0,17%`, financing `+1,64% / +1,57%`.
  - `FX_EM_5`: spread `2,44 bp`, cost `d10 = 0,30%`, financing `+1,65% / +2,75%`.
  - `BTCUSD`: spread `143,7 bp`, nhưng turnover rất thấp (`2,7–5,3×/năm`) nên financing chỉ `+0,70% / +1,41%`.

---

## 2. Những hướng BỊ LOẠI hoàn toàn trên `2015–2019`

1. **TSMOM & Breakout truyền thống (trừ `BTCUSD`):** **TẤT CẢ** `EQ_11`, `CMD_6`, `FX_G10`, `FX_EM5`, `BONDS_CLEAN3`, `ETF_SECT10` và rổ `CTA_TIERA33` / `CTA_ALL49` đều **âm sau phí** (`sh_real = -0,16 .. -0,92`; ngay cả `fut_0x` tốt nhất chỉ `EQ_11 T3_SLOW +0,09`, `BONDS_CLEAN3 T3_SLOW +0,30 → real -0,18`).
2. **Cross-Sectional Momentum & Reversal (`P2_XS`):** **20/20** cấu hình âm hoặc hoà vốn (`X1_EQ11_MOM: -0,79..-1,08`, `X2_EQ11_REV: -1,15..-1,80`, `X3_CMD6_MOM: -0,28..-0,91`, `X4_FX16_MOM: -0,51..-0,91`, `X5b_SECT10_REV_10: +0,03`, `XS_TIERA_BLEND: -0,77`).
3. **Lịch & Vĩ mô (`P3_CAL`, trừ `Pre-FOMC`):**
   - `C1a_TOM_EQ11`: `-0,10 / -0,20 / -0,25` (`cE=+0,54`).
   - `BONDS_CLEAN3_EOM4`: `+0,40 / +0,23 / +0,10` (`nT3=-0,59, p=0,428`).
   - `C1c_EOM_REBAL` (`SP vs TLT / UST / y10`): `+0,04 .. -0,54`.
   - `C3a_VRP_POS_EQ11` & `C3b_VIX_INV_EQ11`: `cE = +0,96..+0,97` (thuần beta cổ phiếu, **thua `BH_EQ11`**).
   - `C4a_STATIC_RP` (`+1,42/+0,90/+0,47`) vs `C4b_MACRO_TILT_RP` (`+1,48/+0,94/+0,50`, `cE=+0,48`): chỉ ăn beta cổ phiếu/trái phiếu `2017–2019`.
4. **ML chu kỳ chậm (`P4_ML`, `H=10/20/60d`, 20 fold quý, purge=`H`):** **TẤT CẢ** rổ `TIER_A_33` âm nặng (`-0,41 .. -1,73`). Duy nhất `ML_H20_RankIC` đạt `mean_IC = +0,0530` nhưng không thắng nổi chi phí & financing (`TIERA33 real = -0,92 / -1,22`).

---

## 3. Hai ứng viên trực giao mới sống sót `Dev (2015–2019)`

### A. `BTCUSD_T4_BRK_d10` — Trend/Breakout Donchian `(20/60/120)` (`0` ML, `2017-05..2019-12`)
| Biến thể | `n_days` | `turn` | `sh (0x / mkp / real)` | `nT3_real` | `p_real` | `corr_INT1` | `corr_BTC_BH` | `yr_sh (0x)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BTCUSD_T4_BRK_d00` | 628 | `7,6×` | `+1,28 / +1,23 / +1,18` | `+0,72` | `0,025` | `-0,03` | — | `[+3,32,+0,29,+0,98]` |
| **`BTCUSD_T4_BRK_d10`** | **628** | **`5,3×`** | **`+1,40 / +1,35 / +1,30`** | **`+0,87`** | **`0,017`** | **`-0,03`** | **`-0,020`** | **`[+3,40,+0,40,+1,14]`** |
| `BTCUSD_T4_BRK_d25` | 628 | `3,5×` | **`+1,47 / +1,42 / +1,37`** | **`+0,96`** | **`0,016`** | `-0,03` | — | `[+3,46,+0,43,+1,21]` |
| `BTCUSD_T1_FAST_d10` | 628 | `4,0×` | `+1,15 / +1,10 / +1,05` | `+0,60` | `0,045` | `-0,02` | — | `[+3,25,-0,74,+1,31]` |
| `BTCUSD_T2_MED_d10` | 628 | `2,8×` | `+1,09 / +1,04 / +0,99` | `+0,54` | `0,066` | `-0,02` | — | `[+3,38,-1,27,+1,34]` |
| `BTCUSD_T5_CTA_d10` | 628 | `2,9×` | `+1,08 / +1,03 / +0,98` | `+0,52` | `0,069` | `-0,03` | — | `[+3,62,-0,92,+0,84]` |
| *Đối chứng `BTC_BH`* | 628 | — | `+0,79 / — / +0,66` | — | — | — | `1,00` | — |

- **Điểm mạnh:** cao nguyên rất rộng qua cả `T1/T2/T4/T5` lẫn `δ ∈ [0,00, 0,25]`; **`corr = -0,02` với Buy-and-Hold BTC** và vẫn lãi **`+0,40`** trong mùa đông crypto `2018`.
- **Cảnh báo bắt buộc:** chỉ có **`2,5` năm** Dev (`1` mã duy nhất), spread Dukascopy rất dày (`144 bp`). **Bắt buộc kiểm định OOS `2020–2024` trước khi tin.**

### B. `PF_CORE3` — Pre-FOMC 24h Drift (`15:55 NY` ngày trước → `13:55 NY` ngày FOMC, `0` ML, `2015–2019`, `38` kỳ họp)
*(Sửa lỗi tải `m1_ticks` cho `USA500/USATECH/USA30`.)*

| Rổ / Mã (`2015–2019`, `n=38`) | `bp0` | `bpm (mkp)` | `sh (0x / mkp / real)` | `nT3_mkp` | `p_m` | `yr (0x/mkp)` |
|---|---:|---:|---:|---:|---:|---|
| `EURUSD` | `+13,75` | `+13,33` | `+1,03 / +1,00 / —` | — | `0,018` | `{+36,9,+17,6,+4,9,+9,5,+0,3} bp` |
| `XAUUSD` | `+12,15` | `+11,74` | `+0,71 / +0,68 / —` | — | `0,073` | `{+10,8,+29,9,+10,3,+6,8,+0,1} bp` |
| `USA30IDXUSD` | `+9,42` | `+8,72` | `+0,77 / +0,71 / —` | — | `0,065` | `{+5,3,+0,6,+13,8,+18,9,+5,8} bp` |
| `XAGUSD` | `+32,28` | `+31,87` | `+0,85 / +0,83 / —` | — | `0,039` | `{+77,2,+68,6,+36,9,+29,9,-47,9} bp` |
| `TLTUSUSD` (`2017–19`, `n=23`) | `+25,28` | `+24,58` | `+1,28 / +1,24 / —` | — | `0,024` | `{+36,9,-1,1,+34,8} bp` |
| **`PF_CORE3` (`YM+AU+EU`)** | — | — | **`+1,17 / +1,13 / +1,09`** | **`+0,84`** | **`0,0075`** | **`[+1,35,+1,66,+1,05,+1,01,+0,34]`** |
| `PF_US_IDX3` (`SP+NQ+YM`) | — | — | `+0,51 / +0,46 / +0,42` | `-0,04` | `0,165` | `[+0,29,-1,23,+0,82,+2,02,+0,71]` |

- **Điểm mạnh:** hiệu ứng kinh tế cổ điển (Lucca & Moench 2015), **`5/5` năm dương**, **`corr = +0,009` vs `FX2` và `-0,004` vs `Gotobi`**.
- **Cảnh báo bắt buộc:** **`EURUSD` và `XAUUSD` suy giảm rõ rệt từ `2015–2016 → 2019`** (`36,9→0,3 bp` / `29,9→0,1 bp`). Rất có thể bị arbitrage mất sau công bố — **bắt buộc kiểm định OOS `2020–2024`.**

---

## 4. Ghép danh mục trực giao trên Dev (`2017–2019`, `InvVol120d` đã sửa lệch đơn vị R vs `%`)

*(Phát hiện & sửa lỗi kỹ thuật: bản chạy đầu ghép `INT 1` đơn vị `R` [`std≈0,5`] trực tiếp với `BTC` đơn vị `%` [`std≈0,006`] làm `InvVol120d` méo tỷ trọng ở 20 ngày warm-up đầu. Đã quy đổi hằng số `÷100` cho nhánh `R` trước khi ghép — 0 lookahead.)*

| Danh mục (`2017–2019`) | `0x` | **`mkp`** | **`real`** | `nT3_mkp` | `p_mkp` | `blkP` | `yr_mkp [17,18,19]` |
|---|---:|---:|---:|---:|---:|---:|---|
| `INT 1` (`FX2 + Gotobi`) | `+1,04` | `+0,88` | `+0,97` | `+0,61` | `0,0660` | `0,0259` | `[+0,79,+0,54,+1,28]` |
| `INT 1 + PF_CORE3` | `+1,35` | `+1,21` | `+1,24` | `+0,84` | `0,0145` | `0,0938` | `[+1,38,+1,00,+1,37]` |
| `INT 1 + BTC_T4_BRK` | `+1,68` | `+1,53` | `+1,57` | `+1,26` | `0,0050` | `0,0040` | `[+2,27,+0,61,+1,74]` |
| **`INT 1 + PF_CORE3 + BTC_T4_BRK`** | **`+1,85`** | **`+1,72`** | **`+1,72`** | **`+1,39`** | **`0,0025`** | **`0,0499`** | **`[+2,22,+1,02,+1,89]`** |

## 5. Kết luận thẳng thắn

- Khám phá toàn diện 49 mã sạch với simulator tái cân bằng liên tục cho thấy **đại đa số factor cổ điển (TSMOM/XS/Calendar/Slow-ML) đều bị phí và financing CFD bán lẻ nuốt trọn** trong `2015–2019`.
- **Chỉ còn 2 ứng viên trực giao mới thật sự đáng đăng ký kiểm chứng trên OOS `2020–2024`** (`BTCUSD_T4_BRK_d10` và `PF_CORE3 Pre-FOMC 24h`), ghép cùng `INT 1` nâng Sharpe Dev `2017–2019` từ `+0,88..+1,04` lên **`+1,72..+1,85`** (`p = 0,0025`, `3/3` năm dương).
- **Bước khoa học đúng tiếp theo:** đăng ký & chạy **kiểm định OOS `2020–2024` sạch (`trials.jsonl`, `dirty=False`)** cho **`BTCUSD_T4_BRK_d10`** (kiểm chứng cả `2020–2024` bull/bear crypto) và **`PF_CORE3`** (xem hiệu ứng Pre-FOMC có chết sau 2019 hay không), giữ nguyên holdout **`2025+` mù 100%**.
