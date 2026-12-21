# Kiểm chứng vi cấu trúc tick gốc (`tk1_*`) & bỏ `dy_*` trên lưới `1m` FX (`EURUSD`, `USDJPY`, `2015–2019`)

> **Kết luận thẳng:** **KHÔNG ĐẠT — đóng sạch hướng lưới `1m` liên tục cho `H ∈ {30, 45, 60}` phút.** Ngay cả khi quét trực tiếp **tick gốc Dukascopy (`~160–180M` tick/mã, `0,00%` null)** để bổ sung `45` feature vi cấu trúc quote-level (`OFI L1`, `lift vs pull`, `run_asym`, `microprice`, `rv5s/noise_ratio`, `burstiness`, `ofi_impact`, `ofi_price_div`), **bỏ toàn bộ `dy_*` chậm**, và lọc riêng khung giờ thanh khoản cao nhất (`08:00–11:30 NY`), cả `288` cấu hình trên tick thật đều không có edge đáng tin cậy: chỉ **`9/288`** có `sh_R > 0`, **`0/288`** có `p_sign_perm < 0,05`, trung vị **`sh_R = −1,166`**, tốt nhất **`+0,456`** (CI 95% **`[−0,47, +1,29]`**, `p = 0,176`).

- Miền dữ liệu: **chỉ `2015–2019`** (khởi động từ `2014-12`). Chưa đụng OOS `2020–2024`, chưa đụng holdout `2025+`, **không ghi `research/trials.jsonl`**.
- Module & test mới:
  - `src/goldenforest/tick_micro_1m.py` — aggregator vector hóa NumPy/Polars O(N) từ tick gốc BBO Dukascopy + hàm tạo `45` feature `tk1_*` nhân quả (không dùng row shift qua gap, có kiểm soát holdout).
  - `tests/test_tick_micro_1m.py` — kiểm toán công thức tay, chia biên tháng bit-for-bit, future-mutation nhân quả bit-for-bit trên toàn bộ `tk1_*`, từ chối holdout, bounds. Kết quả `.venv\Scripts\pytest.exe -q`: **`50 passed in 4.18s`**.
  - `scripts/explore_1m_tk_fx_2015_2019.py` — chạy `18m0s` (`1.075,7s`).
- Dữ liệu cache (git-ignored): `data/derived/tick_micro_1m/{EURUSD,USDJPY}_2014-12_2019-12.parquet`, `data/derived/explore_1m_tk_fx_2015_2019.csv`.

---

## 1. Chất lượng dữ liệu & độ phủ khớp lệnh tick thật

| Mã | Số phút raw-tick (thời gian quét) | Active rows (`08:00–14:55 NY`) | `tk1_ofi_l1_1m` null% | Lệnh tick thật khớp (`no_data`) |
|---|---:|---:|---:|---:|
| `EURUSD` | `1.898.503` (`99,0s`) | `501.257` | **`0,00%`** | `516.167 / 551.484` (**`0 / 0,00%`**) |
| `USDJPY` | `1.896.699` (`81,0s`) | `500.805` | **`0,00%`** | `468.573 / 504.372` (**`0 / 0,00%`**) |

*(Tổng **`984.740` lệnh khớp tick thật, `0` lỗi thiếu dữ liệu**. Kiểm chứng `dy_* = 0,0%` trong mọi mô hình; `tk1_*` chiếm `21,9–50,0%` gain của `LGB`, `ib1_*` chiếm `11,6–20,7%`.)*

---

## 2. Chẩn đoán 0: Phân rã IC đơn biến theo chân trời (`H = 5, 15, 30, 45, 60` phút)

*(Đo Spearman IC trên mẫu `08:00–14:55 NY`, `stride = 5m`: `EURUSD n = 101.216`, `USDJPY n = 101.122`.)*

### `EURUSD` — `tk1_*` có mean-reversion ngắn hạn thật, nhưng yếu hơn biến giá gần 2×

| Nhóm | Feature | `H5` | `H15` | `H30` | `H45` | `H60` |
|---|---|---:|---:|---:|---:|---:|
| `tk1_*` | `tk1_run_asym_5m` | `-0,0254` | `-0,0211` | `-0,0161` | `-0,0149` | `-0,0119` |
| `tk1_*` | `tk1_qdir_5m` | `-0,0247` | `-0,0206` | `-0,0150` | `-0,0133` | `-0,0106` |
| `tk1_*` | `tk1_tick_imbal_5m` | `-0,0247` | `-0,0202` | `-0,0150` | `-0,0137` | `-0,0109` |
| `tk1_*` | `tk1_ofi_l1_5m` | `-0,0237` | `-0,0192` | `-0,0142` | `-0,0140` | `-0,0110` |
| `tk1_*` | `tk1_burst250_share_15m` | `-0,0086` | `-0,0147` | `-0,0178` | `-0,0190` | **`-0,0213`** |
| `tk1_*` | `tk1_ofi_impact_60m` | `-0,0059` | `-0,0107` | `-0,0148` | `-0,0170` | **`-0,0200`** |
| `st1/xm1` | **`st1_range_pos_15`** | **`-0,0457`** | `-0,0402` | `-0,0326` | `-0,0291` | `-0,0252` |
| `st1/xm1` | `st1_dd_high_60` | `-0,0432` | `-0,0412` | `-0,0352` | `-0,0293` | `-0,0249` |
| `st1/xm1` | `st1_mom_5` | `-0,0426` | `-0,0334` | `-0,0270` | `-0,0230` | `-0,0183` |
| `st1/xm1` | `xm1_eur_minus_dxy_r5` | `-0,0409` | `-0,0315` | `-0,0258` | `-0,0217` | `-0,0171` |

### `USDJPY` — cùng quy luật mean-reversion yếu hơn biến giá

| Nhóm | Feature | `H5` | `H15` | `H30` | `H45` | `H60` |
|---|---|---:|---:|---:|---:|---:|
| `tk1_*` | `tk1_tick_imbal_5m` | `-0,0205` | `-0,0103` | `-0,0077` | `-0,0072` | `-0,0077` |
| `tk1_*` | `tk1_qdir_5m` | `-0,0204` | `-0,0099` | `-0,0073` | `-0,0066` | `-0,0073` |
| `tk1_*` | `tk1_ret_late15_sig` | `-0,0203` | `-0,0101` | `-0,0069` | `-0,0054` | `-0,0038` |
| `tk1_*` | `tk1_ofi_l1_5m` | `-0,0185` | `-0,0084` | `-0,0068` | `-0,0066` | `-0,0068` |
| `tk1_*` | `tk1_burstiness_5m` | `+0,0062` | `+0,0101` | `+0,0122` | **`+0,0165`** | `+0,0159` |
| `st1/ib1` | **`st1_up_low_60`** | **`-0,0296`** | `-0,0238` | `-0,0195` | `-0,0142` | `-0,0136` |
| `st1/ib1` | `st1_mom_3` | `-0,0295` | `-0,0196` | `-0,0147` | `-0,0121` | `-0,0109` |
| `st1/ib1` | `ib1_wave_roofing_filter_8` | `-0,0261` | `-0,0138` | `-0,0138` | `-0,0102` | `-0,0096` |

> **Ý nghĩa vật lý:** các biến `tk1_*` phản ánh áp lực dòng quote thật (đặc biệt là `OFI L1`, `run_asym`, `qdir`, `tick_imbal`), nhưng ở khung `5m–60m` trên quote BBO Dukascopy chúng chủ yếu là **phiên bản ồn hơn của mean-reversion giá ngắn hạn** (`st1_range_pos_15`, `st1_mom_3/5`). Đỉnh IC nằm ở `H=5m` (nơi chi phí vòng lệnh đã ngốn `44–49%` biên độ trung vị!) và tụt nhanh về `0,007–0,014` ở `H=30–60m`.

---

## 3. Kết quả đối chứng 4 biến thể (`288` cấu hình tick thật)

- `sh_R > 0`: **`9 / 288`** | `sh_sl1 > 0`: **`1 / 288`** (`+0,099`) | `sh_tp2 > 0`: **`0 / 288`** | `sh_bps > 0`: **`16 / 288`**.
- **`p_sign_perm < 0,05`: `0 / 288`** | `pos_yrs >= 4/5`: **`1 / 288`**.
- Trung vị `sh_R = −1,166` (`min = −3,757`, `max = +0,456`).

### Trung bình theo biến thể (gộp 2 mã × 3 horizon × 4 model × 3 `tail_p`)

| Biến thể | `p` | Khung giờ NY | `ic_va` | `ic_noov` | `overfit_gap` | `sh_R` | `sh_bps` | `mean_bps` | `avg_cost_R` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `BASE_NO_DY` | `112` | `08:00–14:55` | **`+0,0160`** | **`+0,0256`** | `+0,0720` | `-1,152` | `-0,927` | `-0,404` | `0,0905` |
| `TK1_ONLY` | `69` | `08:00–14:55` | `+0,0075` | `+0,0164` | `+0,0729` | `-1,798` | `-1,541` | `-0,655` | `0,0944` |
| `ALL_NO_DY_TK1_FULL` | `157` | `08:00–14:55` | `+0,0132` | `+0,0226` | `+0,0830` | `-1,407` | `-1,183` | `-0,500` | `0,0924` |
| `ALL_NO_DY_TK1_PEAK` | `157` | `08:00–11:30` | `+0,0133` | `+0,0241` | `+0,1066` | **`-0,727`** | **`-0,640`** | **`-0,373`** | **`0,0841`** |

*(So với lần chạy trước có `dy_*`: `EURUSD` mean `sh_R` là `-1,196 / -0,978 / -0,795`, `USDJPY` là `-1,646 / -1,463 / -1,146`. Bỏ `dy_*` giảm nhẹ `LGB overfit_gap` từ `0,21–0,26 → 0,19–0,21` ở full day, nhưng `PEAK` ít dòng hơn lại đẩy `gap` lên `0,26–0,31`.)*

### Cấu hình tốt nhất mỗi `(symbol, variant)`

| Mã | Biến thể | `H` | Model | `tail_p` | `n` | `ic_va` (`noov`) | `gap` | `sh_R` (CI 95%) | `sh_sl1` | `sh_tp2` | `sh_bps` | `mean_bps` | `cost_R` | `p_perm` | `pos_yrs` | `yr_vec` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `USDJPY` | `ALL_NO_DY_TK1_PEAK` | `60` | `Ridge_1e4` | `0,01` | `994` | `+0,009` (`+0,002`) | `+0,071` | **`+0,456`** (`[−0,47, +1,29]`) | `+0,099` | `−0,121` | `+0,704` | `+0,760` | `0,075` | `0,176` | `4/5` | `[+0,78,+1,17,+0,38,+0,33,−0,54]` |
| `EURUSD` | `ALL_NO_DY_TK1_PEAK` | `45` | `LGB` | `0,01` | `931` | `+0,019` (`+0,037`) | `+0,273` | **`+0,141`** (`[−0,75, +1,06]`) | `−0,156` | `−0,414` | `+0,327` | `+0,414` | `0,086` | `0,365` | `2/5` | `[+1,17,+1,43,−0,95,−0,09,−1,96]` |
| `USDJPY` | `BASE_NO_DY` | `30` | `LGB` | `0,01` | `1.867` | `+0,013` (`+0,009`) | `+0,207` | `−0,032` (`[−0,90, +0,86]`) | `−1,020` | `−2,184` | `−0,070` | `−0,039` | `0,119` | `0,518` | `2/5` | `[+1,40,−0,02,+0,58,−2,20,−0,88]` |
| `EURUSD` | `TK1_ONLY` | `60` | `LGB` | `0,01` | `1.263` | `+0,006` (`+0,011`) | `+0,203` | `−0,067` (`[−0,98, +0,87]`) | `−0,547` | `−0,955` | `+0,249` | `+0,284` | `0,081` | `0,555` | `2/5` | `[+1,76,+0,23,−1,31,−0,86,−0,78]` |
| `EURUSD` | `BASE_NO_DY` | `60` | `Ridge_1e5` | `0,01` | `2.067` | `+0,013` (`+0,044`) | `+0,036` | `−0,232` (`[−1,14, +0,70]`) | `−0,642` | `−1,053` | `+0,402` | `+0,351` | `0,073` | `0,692` | `1/5` | `[+1,91,−0,22,−1,85,−0,84,−0,51]` |
| `EURUSD` | `ALL_NO_DY_TK1_FULL` | `60` | `LGB` | `0,01` | `1.370` | `+0,016` (`+0,028`) | `+0,238` | `−0,281` (`[−1,23, +0,61]`) | `−0,769` | `−1,061` | `+0,241` | `+0,240` | `0,081` | `0,716` | `1/5` | `[+1,57,−0,41,−0,40,−0,46,−1,94]` |
| `USDJPY` | `ALL_NO_DY_TK1_FULL` | `60` | `Ridge_1e4` | `0,01` | `1.797` | `+0,006` (`−0,000`) | `+0,057` | `−0,334` (`[−1,26, +0,58]`) | `−1,116` | `−1,477` | `−0,267` | `−0,186` | `0,083` | `0,765` | `1/5` | `[−0,29,−0,83,+0,85,−0,54,−0,75]` |
| `USDJPY` | `TK1_ONLY` | `60` | `Ridge_1e5` | `0,02` | `2.272` | `+0,003` (`+0,004`) | `+0,037` | `−0,751` (`[−1,65, +0,23]`) | `−1,320` | `−1,734` | `−0,583` | `−0,347` | `0,087` | `0,957` | `0/5` | `[−1,57,−0,54,−0,80,−0,94,−0,11]` |

---

## 4. Ba bài học chốt cho hướng `1m`

1. **Thêm vi cấu trúc tick gốc (`tk1_*`) KHÔNG cứu được lưới `1m` liên tục:** `ALL_NO_DY_TK1_FULL` (`sh_R = −1,41`, `ic_va = +0,013`) thua `BASE_NO_DY` (`sh_R = −1,15`, `ic_va = +0,016`) trên cả hai mã; `TK1_ONLY` tệ nhất (`−1,80`).
2. **Bản chất giới hạn nằm ở dữ liệu & cấu trúc chi phí:** Dukascopy chỉ có **quote BBO** (không có tape khớp lệnh `@aggTrade`, không có `large_prints`/`sweeps` ăn sổ lệnh như crypto trên Canopy). Trên `EURUSD/USDJPY`, `tk1_*` chỉ bắt được mean-reversion yếu hơn biến giá ở `5–15m` — nơi chi phí chiếm `44–49%` biên độ trung vị — và phai xuống `0,007–0,014` ở `30–60m` (nơi chi phí vẫn là `7–11% R`).
3. **Lọc giờ thanh khoản cao (`08:00–11:30 NY`) là cải thiện duy nhất có cơ chế rõ ràng** (`sh_R`: `−1,41 → −0,73`, `avg_cost_R`: `0,092 → 0,084`), nhưng vẫn không đủ tạo edge có ý nghĩa thống kê (`USDJPY` cao nhất `+0,456`, `p = 0,176`, `ic_noov = +0,002` — hoàn toàn trong vùng nhiễu của `288` lần thử).

**Khuyến nghị:** Đóng sạch hướng **lưới `1m` liên tục `30–60m`**, giữ lại `features_1m.py` và `tick_micro_1m.py` (đã test sạch, chạy nhanh, `0%` null) để tái dùng nếu muốn ghép thêm feature vi cấu trúc tại **các mốc sự kiện có biến động mạnh** (`C_us_open`, tin vĩ mô, `ECB`). Ngay lúc này, bước có giá trị nhất là chạy **trial OOS `2020–2024` đầu tiên** cho **`US_IDX | C_us_open | d=5, H=240 | both | time exit`** (`ALL-64 RankIC` và `ALL-64 RF d=3, leaf=60`, đang **`+1,58..+1,84`, `5/5` năm, `p_emp = 0,0099`** trên tick thật `2015–2019`).
