# Bàn Giao Toàn Bộ Phiên Làm Việc & Lộ Trình Tối Ưu Sharpe OOS (`2026-12-22`)

> [!IMPORTANT]
> Đọc [`research/PLAN.md`](file:///D:/Projects/golden-forest/golden-forest-extracted/research/PLAN.md) và [`HANDOFF.md`](file:///D:/Projects/golden-forest/golden-forest-extracted/HANDOFF.md) trước, sau đó đọc tài liệu này để nắm toàn bộ kết quả đã xác minh, các ngõ cụt đã đóng và lộ trình tối ưu Sharpe `2020–2024` hướng tới cổng holdout `> 2,0`.

---

## 1. Tóm tắt trạng thái hiện tại (`2026-12-22`)

- **Repo active:** `D:\Projects\golden-forest\golden-forest-extracted` (branch `main`, remote `https://github.com/npmq222/golden-forest.git`, HEAD trước commit docs này: `fd51e03`).
- **Ranh giới cứng & bảo mật:**
  - **TUYỆT ĐỐI KHÔNG** sửa `D:\Projects\canopy` hay đụng VPS Canopy (chỉ tham khảo đọc).
  - **TUYỆT ĐỐI KHÔNG** mở `D:\Projects\golden-forest\MT5_Login.txt`.
  - **Holdout `2025+` mù 100%** (`research/holdout_seal.json`, kiểm qua `goldenforest.seal.is_holdout_month` & `exploration_end_ms()`).
  - [`research/trials.jsonl`](file:///D:/Projects/golden-forest/golden-forest-extracted/research/trials.jsonl): chỉ ghi thêm (append-only), hiện có **`18` trial (`T00001`–`T00018`)**, toàn bộ `T00007`–`T00018` đều `dirty=False`.
  - **Kiểm thử kỹ thuật:** `pytest -q` = **`94/94` pass**.
- **Cổng holdout (`PLAN.md` §5.3):** danh mục/hệ thống bất kỳ có Sharpe lợi nhuận ròng theo ngày gộp **OOS `2020–2024` `> 2,0`** ở chi phí mặc định (`cfd_real`, ngày không lệnh = `0`, `√252`).
- **Chính sách thăm dò (cập nhật của Quang `2026-12-22`):** miền `2015–2024` (`Dev` + `OOS`) là miền phát triển tự do; chỉ có **`Holdout 2025+`** là mù tuyệt đối để xác nhận cuối cùng. Vẫn ghi đủ mọi trial vào `trials.jsonl` để báo cáo trung thực `N`, `DSR`, `PBO`.

---

## 2. Sổ cái 5 trụ cột sống sót `2015–2024` (`|corr| ≤ 0,057` cả 10 cặp!)

Toàn bộ 5 cơ chế đều có lý giải kinh tế rõ ràng, **4/5 hoàn toàn `0` ML**, **4/5 kiểm định 100% tick thật `fill.py`**.

| # | Trụ cột (Trial / Báo cáo) | Cơ chế kinh tế & Dữ liệu | `Dev` (`0x / mkp / real`) | **`OOS 2020–2024` (`0x / mkp / real`)** | **`Full` (`real`)** | Ghi chú độ bền chính |
|---:|---|---|---|---|---:|---|
| 1 | **`FX2_MLP_SW_k0.50`** ([audit](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/audit_fx_carry_g10_gotobi_2015_2024.md)) | `EURUSD + USDJPY`, `H2d`, MLP 5-seed điều chỉnh swap (`tick thật`) | `+0,50 / +0,26 / +0,39` | **`+0,91 / +0,72 / +0,93`** | `8Y` vững | 4/4 ô `(sym×side)` dương `spot_0x`; `corr=+0,11` vs `B4_LONG_USD`; cao nguyên `k∈[0,25..2,00]` (`k=1,0: OOS +1,29/+1,10/+1,36`); `Ridge k=0,5: +0,82/+0,63/+0,96`. |
| 2 | **`G1a_GOTOBI_S`** ([audit](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/audit_fx_carry_g10_gotobi_2015_2024.md)) | `USDJPY` Short sau fixing Tokyo (`0` ML, `0` swap, `assert rollovers==0`, `tick thật`) | `+0,93` | **`+0,81`** (`4/5+`) | **`+0,86`** *(10Y)* | `n=649, +3,05 bp, p=0,004, 9/10+`; cao nguyên `13:00–16:00 JST` (`+2,52..+3,17 bp`); cuối tháng `≥25` gấp đôi **`+5,14 bp` (`8/10+`)**; lan sang **`EURJPY +2,49 bp (p=0,029)`**. |
| 3 | **`PF_CORE3`** (`T00012`, [report](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/trial_T00011_T00014_int1_btc_fomc_oos_2020_2024.md)) | `USA30 + XAUUSD + EURUSD` Pre-FOMC 24h (`0` ML, `tick thật`) | `+1,17 / +1,13 / +1,09` | **`+0,764 / +0,720 / +0,649`** | **`+0,867`** *(10Y)* | `4/5` năm OOS+, `9/10` năm tổng+; cả 3/3 mã đều dương OOS (`USA30 +12,55 bp`, `EURUSD +5,77 bp`, `XAUUSD +2,09 bp`); trơ độ trễ (`lat5s: +0,666`). |
| 4 | **`BTCUSD_T4_BRK_d10`** (`T00011`, [report](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/trial_T00011_T00014_int1_btc_fomc_oos_2020_2024.md)) | `BTCUSD` Donchian `20/60/120`, `δ=0,10` (`0` ML, M1 continuous, `cfd_real=10%/yr`) | `+1,404 / +1,354 / +1,305` | **`+0,880 / +0,810 / +0,740`** | **`+0,941`** *(7,5Y)* | Né sạch crash 2022 (`-0,01`); `corr_BH = +0,241`; spread trung vị **`27,2 bp`** (`n_jmp50=0`); `δ=0,25 → +0,793`; `fee_hi: +0,739`. |
| 5 | **`PRE_CPI_XAUUSD`** (`T00016`, [report](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/trial_T00015_T00018_port5_port6_oos_2020_2024.md)) | `XAUUSD` Pre-CPI `prev 15:55 → 08:25 NY` (`0` ML, `tick thật`) | `+1,282 / +1,253 / +1,212` | **`+1,013 / +0,977 / +0,888`** | **`+1,062`** *(10Y)* | **`5/5` năm OOS+**, `9/10` năm tổng+ (`n=125`); thắng ngày thường (`diff=+10,33 bp, p=0,0250`); trơ độ trễ (`lat5s: +0,877`). |

### Hiệu suất nền khi ghép 5 trụ cột sống sót (chẩn đoán mô tả hậu OOS, chưa ghi trial mới)
- **Tương quan OOS `2020–2024`:** cả 10 cặp **`|corr| ≤ 0,057`**.
- **`fut_0x`:** `InvVol120d` **`OOS = +2,109`** (`8Y = +2,101`) | `EW (2019-sc)` `OOS = +1,900` (`8Y = +2,063`).
- **`cfd_mkp`:** `InvVol120d` `OOS = +1,963` (`8Y = +1,962`) | `EW (2019-sc)` `OOS = +1,755` (`8Y = +1,903`).
- **`cfd_real` (mặc định):**
  - **`InvVol120d`:** **`OOS = +1,944`** (`5/5+`: `{+3,33, +0,40, +2,01, +1,14, +2,92}`, `nT3 = +1,779`, `p = 0,0005`, **`8Y = +1,943`**).
  - **`EW (2019-sc)`:** **`OOS = +1,748`** (`4/5+`: `{+3,14, -0,07, +2,23, +0,56, +3,04}`, `nT3 = +1,564`, `p = 0,0005`, **`8Y = +1,898`**).

### Lịch sử `research/trials.jsonl` (`T00001`–`T00018`)
- `T00001`–`T00002`: `US_IDX C_us_open` (`RankIC +0,133`, `RF -0,273`) — **trượt**.
- `T00003`–`T00006`: `PORT5` cũ có bug `side_sel==0` khóa `busy` — giữ append-only.
- `T00007`–`T00010` (`fixes: T00003..T00006`): `PORT5` cũ sạch (`+0,10/-0,01/+0,42/-0,17`) — **trượt** (`S2`, `M2a`, `M2b`, `S1 TANH` sụp).
- `T00011`–`T00014`: `BTC_T4_BRK (+0,740)`, `PF_CORE3 (+0,649)`, `PORT3 (+1,372 / +1,437)`, `PORT4 (+1,818 / +1,534)` — cả 2 nhánh mới đều sống, sát cổng.
- `T00015`–`T00018`: `PRE_ECB_EU_EQ3 (-0,823)` **sụp**, **`PRE_CPI_XAUUSD (+0,888)` sống xuất sắc**, kéo tụt `PORT5 (+0,990)` và `PORT6 (+1,102)` do `PRE_ECB` ăn `40,6%` risk trong `InvVol120d`.

---

## 3. Sổ cái ngõ cụt ĐÃ ĐÓNG (không lặp lại!)

| Hướng đã thử | Bằng chứng kết thúc |
|---|---|
| `1m → 30/45/60m` liên tục & `tk1_*` vi cấu trúc | `2/180` và `9/288` dương, **`0/288` `p < 0,05`**, trung vị `-1,17..-1,49`. |
| Event-Window nội ngày `60–240m` (`Họ B + Họ A`) | `0/160` cấu hình `p < 0,05` (`min p = 0,195`). |
| `US_IDX C_us_open` (`ALL-64 RankIC / RF`) | `T00001 +0,133`, `T00002 -0,273` OOS `2020–2024`. |
| `S2_US_MACRO_H1d`, `M2a_ECB30`, `M2b_NFP30`, `S1 TANH` | `T00007–T00010`: `S2 -0,47/-0,62`, `M2a -0,43`, `M2b -0,10`, `TANH -0,29`. |
| Mở rộng `FX7 / FX10` & `XS2` | `FX7 H2d MLP -0,05/-0,34/+0,12`; `XS2` sụp `-0,28..-1,54`. |
| `G2` Breedon-Ranaldo & Fixing FX khác | `G2 -1,05 bp (1/10+)`; `WMR16`, `ECB1415`, `NY10`, `Tokyo non-Gotobi`, `AUDJPY Gotobi` đều chết. |
| `LPS` OV/RTH & tách phiên Vàng/Bạc NY | `-0,18..-6,41` sau phí. |
| `EIA Crude` (`222` events) & `8` Pairs MR | `EIA -0,82..+0,02`; `MR_20d/60d BASKET8 -2,01..-2,59`. |
| `TSMOM / XS / Slow-ML (H10–H60d)` trên `EQ/CMD/FX/BONDS/ETF` | `238` cấu hình trên `49` mã sạch: toàn bộ âm sau phí/financing (trừ `BTCUSD`). |
| `Barrier-prob` passive MM, breakout/fakeout & risk-skip | Passive MM `48/48` âm dù ML cắt lỗ 70–85%; breakout `15/15` âm; skip rủi ro làm giảm Sharpe `Gotobi` & `FX2`. |
| **`T00015 PRE_ECB_24H_EU_EQ3_L`** | Dev `+1,275` (`5/5+`) → **OOS `-0,823`** (bẫy QE `2015–2019` đảo chiều hawkish `2020–2024`). |

---

## 4. Kho dữ liệu, hạ tầng & bẫy kỹ thuật cần nhớ

- **Tick bid/ask (`data/dukascopy/`):** 7 mã (`USA500, USATECH, USA30, XAUUSD, EURUSD, USDJPY` 2011–2024; `DEUIDXEUR` chỉ 2011–2013).
- **M1 bid/ask (`data/dukascopy_m1/`):** 53 mã → **49 mã sạch**; **5 mã LOẠI vì chia tách không điều chỉnh** (`VXXUSUSD`, `AAPLUSUSD`, `AMZNUSUSD`, `MSFTUSUSD`, `NVDAUSUSD`).
- **Bẫy thanh khoản ngoài giờ `15:55 NY`:** `UKGILTTRGBP` (`p90 = 162,8 bp`) và `USTBONDTRUSD` (`p90 = 117,6 bp, max 2.138,7 bp`). `BUNDTREUR / TLTUSUSD / IEFUSUSD` sạch (`max ≤ 5,8 bp`).
- **Dữ liệu ngày (`data/daily/`):** `treasury.parquet`, `vix.parquet`, `vxn.parquet`, `cot.parquet`, `putcall.parquet` (chỉ tới `2019-10`), `fred_nfci / stlfsi4 / t5yie / t10yie / usepuindxd`.
- **Lịch sự kiện (`research/calendar/events.csv`):** `4.591` sự kiện (`fomc`, `ecb`, `boj`, `nfp`, `cpi`, `ppi`, `retail_sales`, `eia_crude`, …).
- **Module core mới (`src/goldenforest/`):** `continuous_sim.py`, `daily_panel.py`, `event_window.py`, `factors.py`, `features_1m.py`, `gru_model.py`, `tick_micro_1m.py`, `us_open_panel.py`.
- **Bẫy kỹ thuật:**
  - Polars `Int8` tràn số khi làm `hour * 60 + minute` → luôn `.cast(pl.Int32)`.
  - Polars `NaN > thresh` có thể lọt filter → luôn `.is_finite()`.
  - Mảng numpy từ Polars chỉ đọc → `.copy()` trước khi mutate tại chỗ.
  - Long/Short luôn mô phỏng **riêng** bằng bid/ask thật (tuyệt đối không nhân `-1` để đảo chiều).
  - Mọi nhánh intraday `0` swap phải qua `assert rollovers(entry_ms, exit_ms) == 0`.
  - Commit sạch `src/` & `scripts/` trước khi gọi `goldenforest.trials.record()` (`dirty=False`).
  - Ưu tiên **Colab > GCP** nếu cần VM; mọi tải S3/chi phí tiền phải xin duyệt kèm ước lượng `\$`.

---

## 5. Đề xuất sáng tạo tối ưu Sharpe OOS `2020–2024` vượt cứng **`> 2,0`**

*(Xếp theo tỷ lệ Lợi ích kỳ vọng / Rủi ro overfitting; ưu tiên `0–1` tham số có cơ chế kinh tế rõ ràng.)*

### Tầng 1 — Tối ưu kiến trúc danh mục & Vol-Targeting (`0` ML, `\$0`, rủi ro overfit cực thấp)
1. **Cân bằng rủi ro từng chân (`1/σ_20d`) bên trong `PF_CORE3` & Vol-Managed Event Sizing cho `PF_CORE3` + `PRE_CPI_XAUUSD`:**
   - Hiện `PF_CORE3` chia đều notional `1/3` làm `EURUSD` (`vol ~7%`) bị "đói rủi ro" so với `USA30` (`vol ~15%`).
   - Chia rủi ro bằng `1/σ_20d` nhân quả giữa 3 chân + chuẩn hoá độ lớn lệnh mỗi kỳ FOMC/CPI theo `σ_target / σ_20d` giảm biến động dư thừa ở các kỳ shock (2020/2022) và tăng hiệu suất ở kỳ yên tĩnh (2021/2023/2024).
2. **Trọng số danh mục chống bóp méo nhánh thưa (`Shrinkage InvVol252d` có trần `max_w ≤ 0,35` hoặc `50% EW + 50% InvVol252d` + Portfolio Vol-Targeting):**
   - Khắc phục triệt để bài học từ `T00018`: nhánh event chỉ mở 8–12 ngày/năm làm `InvVol120d` thô dồn 45% tỷ trọng vào 1 nhánh (`PF_CORE3` / `PRE_ECB`). Đặt trần `max_w` hoặc pha `50/50` với `EW` + target vol tổng danh mục ở mức `σ_port = const` giúp nâng cả độ mượt lẫn Sharpe thực.

### Tầng 2 — Nâng cấp cấu trúc 5 trụ cột ĐÃ CHỨNG MINH (`\$0`, khai thác đúng vùng cao nguyên đã kiểm toán)
3. **`Gotobi v2` (`0` ML, `0` swap):**
   - Mở rộng sang rổ **`USDJPY + EURJPY`** cân bằng rủi ro (`EURJPY` đã xác nhận 10 năm `+2,49 bp, p=0,029, 7/10+`).
   - Thoát lệnh **tranche 50% tại `13:00 JST` + 50% tại `15:00 JST`** trên cao nguyên `13:00–16:00 JST` để triệt nhiễu thời điểm thoát.
   - Tăng **`1,5×`** trọng số vào ngày Gotobi cuối tháng (`day ≥ 25`, đã mạnh gấp đôi 10 năm `+5,14 bp, 8/10+`), kiểm chứng thêm exit `TP=0,8R / SL=1,5R`.
4. **`FX2 v2` (`MLP_RG 10-seed + Ridge_1e4` ensemble tại `k = 0,75`):**
   - Nhiễu seed của `MLP_RG` đang rộng (`±0,25` Sharpe). Pha `50% MLP_RG (10 seeds) + 50% Ridge_1e4` (`0` nhiễu seed, `OOS +0,82/+0,63/+0,96`) tại tâm cao nguyên `k ∈ [0,25..2,00]` vừa giảm phương sai seed vừa nâng Sharpe ổn định.
5. **`BTC Trend v2` (`0` ML):**
   - Dùng `δ = 0,25` (giảm turnover, đã nâng OOS `+0,740 → +0,793`) + trần bất đối xứng `w ∈ [-1,0, +2,0]` phản ánh đúng phí financing `10%/yr` & skew dương dài hạn của crypto.
   - *(Tùy chọn tải S3 `< \$0,10` nếu Quang duyệt:)* tải M1 **`ETHUSD` / `LTCUSD`** để biến nhánh 1-coin thành rổ 2–3 coin Crypto Trend trực giao nội tại.
6. **Mở rộng đa lớp tài sản có điều kiện cho `PF_CORE3` & `PRE_CPI` (`0` ML):**
   - Kiểm tra thêm chân **`TLTUSUSD`** cho `PF_CORE3` (đã đạt `+25,3 bp, +1,28, p=0,024` trên Dev `2017–2019`) và chân **`XAGUSD`** / spread **`XAUUSD - USA500`** (beta-neutral trước CPI!) cho `PRE_CPI`.

### Tầng 3 — Khai phá trụ cột mới thực sự (`Pillar 6–7`, `\$0`)
7. **Macro Regimes thưa 0–1 tham số từ `data/daily/` (`FRED` + `COT` + `treasury`):**
   - **Real-Yield (`y10 - T10YIE`) × Gold/Bond:** `XAUUSD` và `TLT` khi thay đổi lợi suất thực 20d âm mạnh (thay vì ML 30 biến nhiễu đã thất bại ở `P4_ML`).
   - **COT Extreme Contrarian (`|cot_z52w| > 1,8`, `H10d–H20d`):** chỉ vào lệnh khi vị thế đầu cơ cực đoan trên `EUR/JPY/Gold/WTI/ES`.
8. **Beta-Neutral Crisis-Alpha / Flight-to-Quality Overlay:**
   - Long `XAUUSD + TLT/IEF`, Short `EQ_11` **CHỈ** khi tín hiệu căng thẳng tài chính kích hoạt (`VIX/RV20` + `VXN/VIX` + `NFCI_c4 > 0`); đứng ngoài lúc thị trường bình thường (`0` phí financing phần lớn năm, ăn lớn ở `2020/2022`).
9. **Execution & Dynamic Sizing Overlay bằng mô hình `P(hit_any)` (`AUC 0,71–0,86`):**
   - Tái dùng kết quả khoa học mạnh nhất từ `explore_barrier_prob_2015_2019.md` đúng chỗ: tối ưu khớp limit ngắn (15–30m rồi fallback market) hoặc dùng `P(hit_any)` làm dự báo `σ` tiến tới để co giãn size cho `Gotobi`, `PF_CORE3`, `PRE_CPI_XAU`.

---

## 6. Kỷ luật chốt trước khi mở Holdout `2025+`

1. Gom các nâng cấp **Tầng 1 + Tầng 2** (tối đa **1–2** tổ hợp gọn, không quét lưới mù trên `2020–2024`) vào **1 đợt thử sạch duy nhất (`T00019`–`T00022`, `dirty=False`)**.
2. Kiểm định mục tiêu **`> 2,0`** đồng thời trên cả `EW` (hoặc `Shrinkage InvVol252d` có trần `max_w ≤ 0,35`) lẫn `InvVol` ở mức chi phí mặc định **`cfd_real`**, chạy đủ **`B0–B4` baselines**.
3. Sau khi đạt cổng (hoặc Quang chấp nhận mức chốt cuối cùng), **viết bản đăng ký xác nhận (đóng dấu OTS/SHA256) và mở kiểm định mù lần duy nhất trên Holdout `2025–2026`**.
