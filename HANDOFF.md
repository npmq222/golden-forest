# HANDOFF (2026-12-24)

> **Đọc trước:** [`research/notes/review_2026-12-23.md`](research/notes/review_2026-12-23.md) — review các commit 20–22/12 và lộ trình
> Tầng 1/2/3. Số liệu tái lập đúng, nhưng Sharpe `+1,94` của 5 trụ cột là số sau chọn lọc (ước lượng thô sau khi trừ chọn lọc: `+1,2`).
> **Quang quyết (2026-12-23): không đóng băng, dự án vẫn ở giai đoạn phát triển tự do.** Không đề xuất đóng băng hay mở holdout
> sớm; tiếp tục thăm dò, ghi đủ trial.
> **Lộ trình ML:** [`research/notes/ml_roadmap_2026-12-23.md`](research/notes/ml_roadmap_2026-12-23.md) — mọi hướng ML theo từng công đoạn, xếp hạng, và **11 lỗi cần sửa**.
> Nặng nhất: swap bỏ qua lãi suất EUR (thổi lãi FX2 OOS), vàng bị tính phí như FX, `blkP` của script INT1 vô nghĩa. **Bốn lỗi này đã sửa.**
> **Danh mục hiện tại: 4 nhánh, không BTC (2026-12-24, `T00021`, [báo cáo](research/notes/trial_T00021_no_btc_oos_2020_2024.md)):** FX2 + Gotobi + PF_CORE3 + PRE_CPI,
> OOS `cfd_real` InvVol `+1,71`, EW `+1,50`, chưa qua cổng 2,0. Mốc so sánh cho nhánh mới là bản này.
> **Bản 5 nhánh có BTC (2026-12-23, `T00019`–`T00020`):** [`fixes_rescore_2026-12-23.md`](research/notes/fixes_rescore_2026-12-23.md) — 5 nhánh OOS `cfd_real` InvVol `+1,829`, EW `+1,673`,
> thay cho `+1,944`/`+1,748`. FX2 `+0,78` thua luật carry không ML `+1,09`: **không gọi FX2 là nhánh ML nữa**.
> **Mô hình sự kiện gộp (Dev 2011–2019): đóng**, xem [`explore_pooled_events_2011_2019.md`](research/notes/explore_pooled_events_2011_2019.md). Mọi thử nghiệm Dev mới dùng
> `goldenforest.validate` (lịch giả, nhãn dịch, so cặp) và ghi một dòng vào `research/dev_ledger.jsonl` bằng `log_dev`.
> **Chỉnh khối lượng theo biến động: không áp dụng** ([`explore_vol_sizing_2015_2019.md`](research/notes/explore_vol_sizing_2015_2019.md)); `goldenforest.volforecast` giữ cho chi phí và nhãn.
> **Bán phần bù biến động bằng VIX futures: đóng** ([`explore_vix_premium_2007_2019.md`](research/notes/explore_vix_premium_2007_2019.md)): `+0,47`, trừ phần theo S&P còn âm.
> **Quang không đánh BTC (2026-12-23):** chỉ tìm FX, vàng, chỉ số, trong ngày đến một tuần. Nhánh BTC đã rời danh mục (Quang duyệt 2026-12-24); 2017–2019 bỏ BTC: InvVol `+2,17`, EW `+2,03` (có BTC `+2,50`/`+2,41`).
> **Săn phương pháp ([báo cáo](research/notes/explore_feature_hunt_2012_2019.md)):** 256 lượt thử trên 2012–2016, 22 ứng viên, 4 đạt trên 2017–2019 (may mắn cho khoảng 2), chưa cái nào đáng giao dịch.
> Ý tưởng mới chấm bằng `goldenforest.feature_lab`; ba feature từng giữ (`efficiency_switch_4h`, `turnaround_tuesday`, `yield10_20d_equity`) đều không qua 2020–2024 (`T00026`).
> **RL và mạng chuỗi: đóng cho hướng giá** ([RL](research/notes/explore_rl_2012_2016.md), [transformer, TCN, GRU](research/notes/explore_deep_models_2012_2019.md)). Biến động 4 giờ: LightGBM là đủ.
> **Lọc phí/biến động: đóng** ([`explore_cost_vol_filter_2012_2019.md`](research/notes/explore_cost_vol_filter_2012_2019.md)): FX2, Gotobi kém đi; đảo chiều 30 phút có lãi gộp 0,27 bp, nhỏ hơn riêng hoa hồng (0,50 bp).
> **Nhánh lịch chỉ số Mỹ: đóng** ([`trial_T00022_T00023_index_calendar_oos_2020_2024.md`](research/notes/trial_T00022_T00023_index_calendar_oos_2020_2024.md)): Dev `+1,10`, OOS `+0,33`, danh mục chỉ thêm `0,046`.
> Không giữ lại riêng hiệu ứng nào theo kết quả OOS. Danh mục vẫn là 4 nhánh.
> **Khảo sát nguồn dự báo trước tin** ([`survey_news_forecast_sources_2026-12-24.md`](research/notes/survey_news_forecast_sources_2026-12-24.md)): không mua đồng thuận; đánh sau tin không đáng thử thêm.
> **Dự báo CPI của Fed Cleveland so với đồng thuận: đóng** ([`trial_T00024_cpi_nowcast_gap_2013_2024.md`](research/notes/trial_T00024_cpi_nowcast_gap_2013_2024.md)): lỗ 4–5 bp mỗi kỳ ở cả hai giai đoạn.
> **FX cuối tháng theo S&P 500: đóng** ([`trial_T00025_month_end_fx_2012_2024.md`](research/notes/trial_T00025_month_end_fx_2012_2024.md)): Dev `+8,1` bp mỗi tháng, OOS `-6,2`.
> **22 ứng viên của đợt săn trên 2020–2024, nhánh trước ngày nghỉ, cách chia tỷ trọng mới: không nhận gì** ([`trial_T00026_T00029_hunt_finalists_preholiday.md`](research/notes/trial_T00026_T00029_hunt_finalists_preholiday.md)).
> Đảo chiều 30 phút FX, tín hiệu mạnh nhất đến 2019, đã mất từ 2020. Để qua cổng 2,0 cần một nhánh mới không tương quan, Sharpe khoảng 1,0.
> **OI và khối lượng thật của futures CME: đóng** ([`trial_T00030_futures_open_interest_2012_2024.md`](research/notes/trial_T00030_futures_open_interest_2012_2024.md)): 0/42 ô có lãi sau phí. Bảng `data/derived/futures_oi_daily.parquet` dùng lại được.
> **Giữ trước tin lớn ở thị trường khác: đóng; hai nhánh trước tin lỗ ở 2012–2014** ([`trial_T00031_pre_event_breadth_2012_2024.md`](research/notes/trial_T00031_pre_event_breadth_2012_2024.md)):
> 0/12 ô được nhận. PRE_CPI -9,8 bp (39 lệnh), PF_CORE3 -7,7 (24 lệnh), Gotobi +3,6 (213 lệnh): `+1,71` có thể lạc quan. Danh mục chưa đổi.
> **Chín luật mới (2012–2024): đóng** ([`trial_T00032_premium_batch_2012_2024.md`](research/notes/trial_T00032_premium_batch_2012_2024.md)): 0/9 qua cả hai giai đoạn.
> **Ba nhánh trên 2003–2011** ([`check_sleeves_2003_2011.md`](research/notes/check_sleeves_2003_2011.md)): Gotobi giữ được (+4,8 bp, 9/9 năm dương), **PRE_CPI hỏng** (-3,0 bp), trước FOMC chưa rõ.
> Bỏ PRE_CPI thì OOS còn InvVol `+1,52`, EW `+1,27` (`T00033`). **Chờ Quang quyết có bỏ PRE_CPI không;** danh mục chưa đổi.
> Gotobi: gửi lệnh sớm để khớp đúng 09:55:00 Tokyo; trễ 5 giây mất khoảng 0,5 bp.
> **MT5 Darwinex Zero: không cần ghi live** (Quang quyết 2026-12-23, bộ ghi đã gỡ; code ở commit `17719b4`): máy chủ còn giữ tick cũ, thấy tới 2026-01. Tài khoản chỉ có 38 futures
> (swap tắt) và 3 cặp FX chỉ xem giá; không có USDJPY, XAUUSD, CFD Dow, BTC.

Bàn giao cho agent tiếp theo. Đọc `research/PLAN.md` trước (nguồn sự thật cho quy trình), sau đó đọc file này và bản tổng hợp phiên đầy đủ + lộ trình tối ưu Sharpe OOS tại [`research/notes/session_handoff_2026-12-22.md`](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/session_handoff_2026-12-22.md).

## Người dùng và cách làm việc

- Quang, nói tiếng Việt; trả lời bằng tiếng Việt.
- Agent tự lo toàn bộ git (commit, push, giữ worktree sạch); file nháp để ngoài repo (`D:\canopy_work\golden-forest`
  hoặc scratchpad). Commit kết thúc bằng `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Quyết định:** đưa từng mục một, mỗi lựa chọn kèm lý do và điểm yếu, nêu đề xuất; không dùng hộp chọn nhiều đáp án
  (AskUserQuestion). Quang muốn tự chọn lần lượt.
- **Quy tắc mới (Quang, 2026-12-24):** việc miễn phí thì tự chọn, tự chạy rồi báo kết quả, không chờ duyệt; được chạy thoải mái trên OOS 2020–2024
  (vẫn ghi đủ trial, để biết số lần thử khi mở holdout). Tải S3 không cần hỏi trong mức **125 USD** credit miễn phí: ước tính trước mỗi lần tải,
  cộng dồn ở dòng dưới, gần hết thì dừng và báo. **Vẫn phải hỏi:** khoản tiền khác, và mở giá holdout từ 2025.
- **Đã tiêu S3 (cộng dồn, ước tính):** khoảng 0,28 USD, gồm 0,03 USD nến 2003–2010 (2026-12-25) và 0,25 USD ghi nhận được (31 mã M1, 2026-12-20). Các lần tải tick trước đó chưa có số trong sổ.
- Quang không muốn quy trình bị chốt cứng kiểu pre-registration (lý do canopy không xuất bản được): thăm dò tự do
  trên miền phát triển, chỉ cố định luật chống rò rỉ và cổng.

## Bí mật và giới hạn

- **Databento** (futures CME, giá hỏi 2026-12-24 bằng `metadata.get_cost`; đã tải `statistics`, tiêu cộng dồn 4,30 USD theo giá báo): khoá ở biến môi trường `DATABENTO_API_KEY`, thư viện đã cài.
  `statistics` 12 futures, mọi kỳ hạn, 2010–2024 (OI, khối lượng, giá thanh toán ngày): 4,30 USD. `ohlcv-1m`: khoảng 18 USD mỗi mã 2010–2024.
  `trades` 2012–2024: GC 381, 6E 321, 6J 203 USD; ES khoảng 63–175 USD mỗi năm. `mbp-1` không rẻ hơn `trades`. Số credit còn lại phải xem trên trang tài khoản.
- Không bao giờ in hay commit khoá. Khoá S3 Dukascopy: biến môi trường người dùng `DUKASCOPY_S3_ACCESS_KEY_ID`,
  `DUKASCOPY_S3_SECRET_ACCESS_KEY`; FRED: `FRED_API_KEY` (đọc qua registry HKCU\Environment nếu tiến trình chưa có;
  xem `fetch_dukascopy.credentials()`, `build_events.api_key()`). Không mở `D:\Projects\golden-forest\MT5_Login.txt`.
- **Holdout** (2025-01-01 trở đi; seal `research/holdout_seal.json`, đọc qua `goldenforest.seal`): chỉ được đọc
  schema, số dòng, số null, số file; không bao giờ đọc hay in giá. Các script tải và đọc đều từ chối tháng chạm holdout.
- AWS: org o-2d8dg3hdip, budget alert $10/tháng; bucket `cfg-public-proper-wallaby` (eu-west-1, Requester Pays).

## Trạng thái (PLAN mục 6)

1. Seal holdout — xong.
2. Tải dữ liệu — xong (xem PLAN mục 1): tick S&P, Nasdaq, Dow, vàng, EURUSD, USDJPY 2011–2024, DAX 2011–2013;
   nến phút 22 mã feature; số liệu ngày; DXY tổng hợp; lịch tin 4.591 sự kiện.
3. Kiểm tra dữ liệu — xong: ngày xấu `research/calendar/bad_days.csv`; miền phát triển chốt **2015–2024** (chỉ số
   trước 2015 không có spread hoặc mất đầu phiên cash).
4. Engine và công cụ — xong: `fill.py` (khớp lệnh trên tick, có simulator tham chiếu), `continuous_sim.py` (tái cân bằng liên tục có buffer, có tham chiếu scalar), `backtest.py`, `trials.py` (sổ trial chỉ ghi thêm, hiện **`23` trial `T00001`–`T00023`**), `stats.py` (cụm, bootstrap), `events.py` (cú sốc họ B), `ticks.py`. **`94/94` test pass.**
5. **Thăm dò — đang làm.**
   - Xong: mô tả 2015–2019 (`research/notes/describe_2015_2019.md`).
   - Xong v1 (2026-12-20, `research/notes/features_ic_cv_2015_2019.md`) + Red-Team Audit & brainstorm 4 subagent
     (`research/notes/feature_brainstorm_audit_2026-12-20.md`).
   - **Xong tải dữ liệu mở rộng (2026-12-20):** 31 mã M1 Dukascopy 2011–2024 (`1,67 GB`, ~\$0,25; bỏ `J10YRTRJPY`
     đứng giá 2019–2024) + 5 chuỗi FRED nhóm 12 (`fred_t5yie`, `fred_t10yie`, `fred_nfci`, `fred_stlfsi4`,
     `fred_usepuindxd`; bỏ `BAMLH0A0HYM2` vì chỉ từ 2023-12-19).
   - **Xong v2 + sửa bug `backtest.py` + CV tick thật (2026-12-20, `research/notes/features_v2_tick_ml_2015_2019.md`):**
     - Sửa bug `backtest.py` (`ref` và `cost` neo tại `dec` thay vì `T`), toàn bộ bug DST/`C_tokyo`/`prev_us_close`/
       `ms_impact_corr_48`/`xm_resid_sp_r60`/`scheduled==True` trong `features.py`, thêm `slot20`. **43/43 test pass.**
     - Cài `scikit-learn`, `lightgbm`, `xgboost` (ưu tiên chạy **Colab hơn GCP** khi chạy VM nặng).
     - `features_v2_2015_2019.parquet`: `45.376` dòng × `333` feature (`276` cơ bản + `35` tick micro + `22` composite
       từ `src/goldenforest/factors.py`).
     - CV có purge trên **tick thật (`fill.py`, `ref = dec`, `R = slot_vol_20`, phí 37,5/M, trễ 1s)** cho
       `US_IDX | C_us_open`: `F_ev_plus_tk | rf` Sharpe **+1,98** (`USA30` +2,81/+1,80, `USATECH` +0,91/+0,94),
       `F_ev_clean | xgb` **+1,92**, `F_ev_tk_t1 | ridge_z` **+1,65** (`time60` thắng áp đảo `tp2sl1`/`tp1sl1`;
       `SHORT` mạnh hơn `LONG` ở cả 2018 và 2019, vượt xa `B1/B2/B4`).
   - **Xong quét độ bền `US_IDX | C_us_open` (2026-12-20, `research/notes/sweep_us_open_2015_2019.md`):**
     - Cao nguyên rộng ở `d=5, H ∈ {60, 120, 240}` (`d=1` nhiễu); `market` >> `limit 60s`, không nhạy phí (`37,5` vs `52,5/M`), trễ (`1s..5s`), bước giá (`0,001..1,0`); `time ≥ sl1_notp ≈ tp3_sl1 > tp2_sl1 >> tp1_sl1`.
   - **Xong kiểm toán pháp y sim engine & Sharpe `2–3` (2026-12-20, `research/notes/sim_audit_2026-12-20.md`):**
     - **Engine & pipeline SẠCH 100%:** `simulate == simulate_reference` (`0/4.187` lệch khi cắt `+300s`, `0/1.350` lệch limit), `max diff = 0,000e+00` so công thức tay, `panel` vs `tick_pnl` khớp PnL gốc `3,47e-18`, mutation test tick tương lai `0` lệch, `0` quote chéo / rollover / null.
     - **Lý do thấy Sharpe `2,0–3,1`:** năm `2018` cực dị biệt cho continuation (`B1_sh = +1,09` vs `2015–2017/2019` đều âm), SE lớn (`~1,2–1,3`), drift ngưỡng `tr_q80` (`15–19%` năm 2018 → `26–33%` năm 2019), chọn đỉnh lưới `48` cell, chấm danh mục 3 mã tương quan cao. LOYO 2015–2019 (`ridge_z a=1e7`): `H=120 +1,12`, `H=240 +1,07` (`2015` âm).
     - **`rf` sụp khi kiểm kỹ** (`H=120` 2019 `exact20%` rơi `+1,22→+0,40`, bỏ top 3 ngày `→+0,14`; `H=240` shuffle `p_emp=0,317`). Chỉ **`ridge_z_t1` (`d=5, H=240`)** giữ được độ bền (`IC` dương 4/4 năm `2016–2019`, `18–19` gộp `sh_R=+2,11`, `sh_bps=+1,83`, `sh_exact20=+2,37`, shuffle `p_emp=0,0297` trước hiệu chỉnh đa kiểm định).
   - **Xong đào sâu, Clustered MDA & tuning chống overfit (2026-12-20, `research/notes/explore_mda_tune_2015_2019.md`):**
     - **Đã loại sạch:** `Gao 15:30/15:00` (âm hết), `NY 10:00 cut` (âm), `XAUUSD C_tokyo` (`IC=+0,134` là mean-reversion qua đêm bị spread ăn sạch), `FX A_all F_mda_fx (+2,66)` (**bắt sống ~75% MDA selection bias** qua strictly nested CV: sụp về `−0,91..+0,17`). `115/164` `ecb_presser` trùng phút `jobless_claims` lúc `08:30 NY` (`claims` bỏ ECB tụt `+1,02→+0,37 bp`).
     - **Phát hiện phụ (0 ML, tick thật):** `ECB` statement `d5_H30` tiếp diễn `5/5` rồi `ecb_presser` đảo chiều `4–5/5`; `EURUSD nfp d5_H30` fade `+7,66 bp (5/5)`; `USDJPY Nakane Gotobi` `+1,07` vs `−0,50 bp`; `DEUIDXEUR C_us_open` `sh_hi=+0,72 (5/5)`.
     - **Bước ngoặt vượt đứng red-team (`US_IDX | C_us_open | d=5, H=240 | BOTH = q80 cont + q20 fade`, 0 MDA peek, tick thật `2015–2019`, `B1=-0,44, B2=-1,26`):**
       - **`ALL-64 | RankIC` (`0` hyperparam):** `IC=+0,109 (5/5)`, **`sh_both=+1,58 (5/5)` `[+0,6,+1,2,+1,8,+3,0,+1,5]`**, `clip3=+1,72`, `raw-bps=+1,44`, `rr120=+1,52`, CI 95% `[+0,72,+2,40]`, shuffle 100× **`NULL=−0,59, max=+1,15, p_emp=0,0099`**! Single-sym: `U30 +1,68, NQ +0,76, SP +0,89`.
       - **`ALL-64 | RF (depth=3, leaf=60)`:** `IC=+0,115 (5/5)`, **`sh_both=+1,84 (5/5)`**, `clip3=+1,80`, `rr120=+1,65`, `sh_bps=+1,51`, single-sym `+1,52 / +1,09 / +1,38`.
       - **`Nested-Top12 | Ridge(1e4)`:** `sh_both=+1,36 (5/5)`, shuffle 100× **`NULL=−0,52, max=+0,81, p_emp=0,0099`**.
   - **Xong thăm dò lưới 1m liên tục `H ∈ {30, 45, 60}` phút (2026-12-21, `research/notes/explore_1m_30_45_60_2015_2019.md`):**
     - Module `src/goldenforest/features_1m.py` (114–116 feature 1m: `st1_*`, `ib1_*` via `interbar`, `ms1_*`, `xm1_*`, `cal1_*`, `dy_*`, `8–13s/mã`) + `tests/test_features_1m.py` (**46/46 test pass**) + `scripts/explore_1m_30_45_60_2015_2019.py` (tick thật `fill.py`, `501.094` lệnh khớp, `0` `no_data`, `2015–2019`, 5-year LOYO, rolling 20d thresholds).
     - **Kết quả ÂM toàn diện (180 cấu hình):** chỉ `2/180` có `sh_R > 0` (`EURUSD 60 LGB 0,01: +0,374, p=0,211, 2/5 năm`; `USATECH 30 LGB 0,01: +0,093, p=0,439, 3/5 năm`; trung vị `−1,489`). **15/15 ô `(symbol, H)` và 12/12 ô `(model, tail_p)` đều âm.**
   - **Xong kiểm chứng vi cấu trúc tick gốc (`tk1_*`) & bỏ `dy_*` trên `EURUSD`, `USDJPY` (2026-12-21, `research/notes/explore_1m_tk_fx_2015_2019.md`):**
     - Module `src/goldenforest/tick_micro_1m.py` (aggregator NumPy/Polars O(N) từ tick gốc BBO Dukascopy → `45` feature `tk1_*`: `OFI L1`, `lift vs pull`, `run_asym`, `microprice`, `rv5s/noise_ratio`, `burstiness`, `ofi_impact`, `ofi_price_div`; `81–99s/mã`, **`0,00%` null**) + `tests/test_tick_micro_1m.py` (**50/50 test pass**) + `scripts/explore_1m_tk_fx_2015_2019.py` (`984.740` lệnh tick thật, `0` `no_data`, `288` cấu hình, `dy_* = 0,0%`).
     - **Kết quả ÂM — đóng sạch hướng lưới `1m` liên tục `30–60m`:** `9/288` có `sh_R > 0`, **`0/288` có `p_sign_perm < 0,05`**, trung vị `−1,166`, tốt nhất `USDJPY PEAK H=60 Ridge_1e4 tail=0,01: +0,456` (CI `[−0,47, +1,29]`, `p=0,176`, `ic_noov=+0,002`). `ALL_NO_DY_TK1_FULL` (`−1,41`, `ic=+0,013`) thua `BASE_NO_DY` (`−1,15`, `ic=+0,016`); `TK1_ONLY` tệ nhất (`−1,80`). IC đơn biến `tk1_*` mạnh nhất ở `H=5m` (`−0,021..−0,025`) nhưng là mean-reversion ồn hơn biến giá (`st1_range_pos_15: −0,046`) và phai còn `0,007–0,014` ở `30–60m`. `LGB overfit_gap` vẫn `0,19–0,31` ngay cả khi bỏ `dy_*`.
     - Giữ lại `features_1m.py` và `tick_micro_1m.py` (sạch, nhanh, nhân quả) để tái dùng cho mốc sự kiện biến động mạnh.
   - **Xong trial OOS `2020–2024` đầu tiên: `T00001` & `T00002` (2026-12-21, `research/notes/trial_T00001_T00002_us_open_oos_2020_2024.md`):**
     - Commit code sạch `3bf6e13` (`src/goldenforest/us_open_panel.py`, `tests/test_us_open_panel.py`, `scripts/run_trial_us_open_oos.py`, **`53/53` test pass**). Kiểm định đối chiếu `2015–2019` khớp bit-for-bit (`3.413/3.413`, `max|diff| = 0,000e+00`, `bad_feats = 0`, tái lập `RankIC +1,58` & `RF +1,84`).
     - Panel `2015–2024`: `7.039 × 97` (`3.626` dòng OOS `2020–2024`, `avg cost_R` giảm `0,0884 → 0,0478 R`). Ghi `research/trials.jsonl` (`dirty=False`, `baselines={}` vì cả 2 đều trượt cổng).
     - **`T00001` (`ALL-64 | RankIC`, 0 HP) — TRƯỢT CỔNG (`>2,0`):** Portfolio **`sh_R = +0,133`** (`sh_bps = −0,150, clip3 = +0,392, IC = +0,040, yr = [−0,44,+2,10,−0,90,+0,37,+0,11], B0 p = 0,383`). Single-sym: `USA500 −0,090`, **`USATECH +0,213 (IC +0,080, 5/5 năm dương!)`**, `USA30 +0,202`.
     - **`T00002` (`ALL-64 | RF d=3, leaf=60, 5 seeds`) — TRƯỢT CỔNG (`>2,0`):** Portfolio **`sh_R = −0,273`** (`sh_bps = −0,265, IC = +0,015, yr = [−0,49,+1,26,−0,81,+0,36,−1,86], B0 p = 0,722`). Single-sym: `USA500 −0,546`, **`USATECH +0,469 (IC +0,062, 4/5 năm dương, clip3 +0,686)`**, `USA30 −0,443`.
     - Chẩn đoán: **không phải do chi phí/drift**, mà do alpha `C_us_open` đổi regime (`2021` thắng lớn, `2020/2022/2024` sụp). `USATECH` giữ IC dương bền nhất nhưng vẫn xa cổng `2,0`.
   - **Xong Phase A — Benchmark model, cửa sổ lấy mẫu & tần suất train (`2015–2019`, `research/notes/bench_models_sampling_2015_2019.md`):**
     - `15.617` sự kiện khử trùng (`A_all=3.834`, `B_shock=5.997`, `C_us_open=5.786`), `302` feature dừng, tick thật `fill.py` (`H=60m`, cache `exit3` `no_data=2/0,01%`), `2017–2019` purged walk-forward, 3 seed; cài thêm `catboost 1.2.10`.
     - Cửa sổ ngắn/train dày tăng rõ `lift_q95` (`Long Ridge_1e4`: `exp_annual -0,089` → `roll12m_monthly +0,102`, `+0,191 R`; `Short LGB_Huber exp_q`: `l95=+0,231, R=+0,109, sh=+0,54`). **`Pooled (side_dir)`** thắng tách `Long`/`Short` 2–3× về OOF IC (`MLP_RG +0,0281`, `LGB_Huber +0,0269`, `Ridge_1e4 +0,0268`, `ENet +0,0261`; `ExtraTrees q95 l=+0,262, R=+0,110`; `ens_eq q95 l=+0,192, R=+0,041`). `LGB_exit3` giảm `overfit_gap` (`0,29–0,36` vs `0,41–0,54`). **Bỏ `CatBoost`** (yếu nhất, chậm) và **`ens_tmw_wf`** (ồn hơn `ens_eq`).
     - Phân rã họ × tài sản chỉ ra lý do cần Phase B: `XAUUSD` (`IC=-0,055..-0,081`) và `A_all` (`-0,024..-0,034`) kéo sụp model gộp; chỉ `B_shock` (`IC +0,021..+0,031`) và `FX` (`Long ens_tmw_wf q95 l=+0,278, R=+0,142, sh=+0,85`) dương ở `H=60m`.
   - Lưu ý: chat chỉ làm việc trên `golden-forest` (chỉ đọc `canopy` để tham khảo).
   - **Xong Phase B — Event-Window `Họ B + Họ A` (`5m/15m`, `H ∈ {60, 240}m`, `2015–2019`, `research/notes/explore_event_window_2015_2019.md`):**
     - Module [`src/goldenforest/event_window.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/event_window.py) + test [`tests/test_event_window.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_event_window.py) (**`56/56` pass**, đột biến tương lai `max|diff|=0,0`). Tách `US_IDX` (`36.653` dòng `stride 15m`, `56f`, loại `swp_dist_asia_hi/lo` bị null `99,95%` ở `2016–2017`) và `FX` (`33.906` dòng, `61f`), `no_data=0,00–0,05%`, `avg_cost_R=0,034–0,091`.
     - **Chất lượng tín hiệu tốt hơn Phase A rõ rệt:** `Pooled (side_trig)` thắng tách `Long`/`Short`; `exp_quarterly` thắng `roll18m_quarterly` (`US_IDX H=60`: `RankIC +0,0380 [3/3] gap=+0,016`, `LGB_Huber +0,0355 [3/3]`; `FX H=240`: `ens_eq +0,0354 raw95 R=+0,084`, `CORE+REG Ridge +0,0357`, `LGB_exit3 +0,0308 [3/3]`).
     - **Kết quả khớp lệnh không chồng lấn (1 vị thế/mã) ÂM/YẾU — đóng nhánh nội ngày `60–240m`:** **`0/160` cấu hình có `p_sign_perm < 0,05`** (`min p=0,195`). Tốt nhất `FX H=240 Pooled exp_q ALL LGB_Huber`: `BOTH sh=+0,55 (p=0,195, EURUSD=-0,25, USDJPY=+0,86)`; `US_IDX H=60 roll18m CORE+EVW LGB_Huber`: `NO95 sh=+0,32 (p=0,300)`. Do biên `raw95` mỏng so với `avg_cost_R` và tụ cụm thời gian (`raw95 +0,084..+0,142 R` sụp về `-0,033..-0,036 R` khi khóa 1 vị thế/mã).
   - **Xong Multi-Day (`OV`, `H1d`, `H2d`, `H5d`) + Vĩ mô lớn (`Họ A`) + `GRU_seq` (`2015–2019`, `research/notes/explore_multiday_gru_2015_2019.md`):**
     - Cài `torch 2.16.0+cpu` (`$0`); thêm [`src/goldenforest/gru_model.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/gru_model.py), [`src/goldenforest/daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/daily_panel.py), [`tests/test_daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_daily_panel.py), [`scripts/explore_multiday_gru_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_multiday_gru_2015_2019.py) (**`59/59` pass**, đột biến tương lai `max|diff|=0,0` cả tabular lẫn sequence `20×11`).
     - **`spr_R` giảm 10–30×** (`FX H2d=0,0051, H5d=0,0032`; `US_IDX H5d=0,0103`; `XAUUSD H5d=0,0141`). Chấm song song `swap=0` (futures) và `swap=CFD` bảo thủ (`treasury.y3m + markup`).
     - **Đột phá 2 nhánh trực giao (chưa đụng OOS `2020–2024`!):**
       - **`FX H2d / H5d` (`15:55 NY`):** top 9/10 M1, IC dương **3/3 năm** (`H2d MLP_RG: IC=+0,052, B80 sh=+0,90/+0,72, yr=[+1,01,+0,62,+1,07], p=0,061/0,120`; `H2d LGB: IC=+0,054, sh=+0,88/+0,71`; `H2d RankIC: IC=+0,068, sh=+0,80/+0,59, S20=+1,17 vs B4S=-1,09`; `H5d RankIC: IC=+0,086, B80=+0,74/+0,47, B90=+0,96/+0,71`).
       - **`US_IDX MACRO H1d` (`Họ A`):** **`RankIC` (0 HP): `IC=+0,1291 [3/3], B80 sh=+0,89/+0,77 (p=0,043/0,084), YM +0,77 / SP +0,86 / NQ +0,54`**; `Ridge_1e4`: `IC=+0,1333 [3/3], NO80_fol sh=+1,08, B80=+0,65/+0,56`. (0-ML: `US_IDX ppi H1d +0,506 R (5/5+)`, `FX retail_sales H5d -0,305 (0/5+)` → fade!)
     - **`GRU_seq`:** `overfit_gap` thấp hơn 2–4× (`0,14–0,28` vs `0,40–0,73`) và là model duy nhất dương trên `XAUUSD H5d` (`+0,49/+0,30`), nhưng **thua rõ `RankIC`/`Ridge`/`MLP_RG`/`LGB` khi đứng riêng** ở cỡ mẫu ngày vài nghìn dòng.
   - **Xong kiểm định parity `M1`/tick & stress test danh mục 5 nhánh trực giao (`2015–2019`, `research/notes/explore_portfolio_sleeves_2015_2019.md`):**
     - Mở rộng [`src/goldenforest/daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/daily_panel.py) (`FX_G10`, `EQ_GLOBAL`, `CMD_5` = 23 mã, `attach_m1_bidask_labels` có `swap 0×/1×/2×`, cờ `ev_is_*`), [`tests/test_daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_daily_panel.py) (**`60/60` pass**), [`scripts/explore_portfolio_sleeves_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_portfolio_sleeves_2015_2019.py).
     - **Check 0 (`M1 bid/ask` vs tick thật `fill.py`, 6 mã):** **`corr = 0,99990–0,99998`**, lệch TB `< 0,0007 R`, `no_data = 0,06–0,19%`.
     - **2 nhánh thật đứng vững (tick thật, `corr = -0,06`):** **`S2_US_MACRO_TICK_H1d | RankIC` (0 HP)** vọt lên **`sh = +1,07 / +0,98 / +0,88 (p = 0,037 / 0,060, IC = +0,136 [3/3], noTop3 = +0,65)`** nhờ cờ `ev_is_ppi (+0,105)` vs `ev_is_retail_sales (-0,105)` (12/12 fold cùng dấu!); **`S1_FX_TICK_H2d`** (`LGB +0,96/+0,79/+0,62 p=0,049`; `MLP +0,90/+0,72/+0,53 [3/3 năm+]`; `RankIC +0,80/+0,59/+0,37`). Nhánh phụ `S1_FX_G10_H2d_XS2 | MLP_RG`: `n=2.896`, **`+0,90/+0,31 (p=0,052, [3/3 năm+])`**.
     - **Đã loại sạch nhánh kéo sụp:** `S3_FX_MAC_FADE` (`-1,27..-1,56`), `S5_CMD5` (`-1,14..-2,85`), `S4_EQ_GLOB_H1d_noWk_XS2` (`-2,86`), và chỉ số Âu/Á làm loãng tin Mỹ (`+1,07 → +0,31`). Ghép ngây thơ Portfolio A (`4` nhánh tick, `RankIC EW`): `+0,55/+0,35/+0,16` (`p=0,191`); Portfolio B (`5` nhánh 23 mã): `-0,55..-1,54`.
   - **Xong thăm dò 5 nhánh cấu trúc trực giao mới (`N1–N5`, `2015–2019`, `research/notes/explore_new_orthogonal_sleeves_2015_2019.md`):**
     - Bắt sống & sửa lỗi đảo dấu chi phí (`sign=-1`) ở `N2a_FADE` / `N2b_FADE`: sau phí thật, **cross-timezone lead-lag sụp hoàn toàn** (`N2a_1555_FADE +1,34 → -0,14`, `N2b_0300_FADE +1,33 → -0,01`; `N3a/N3b/N5a` đều âm/phẳng; `N1_PRE_FOMC` yếu `+0,33, 2/5+`; `N5b_VRP` `+0,78` gần `B4_LONG +0,63`).
     - **Đột phá 100% tick thật, `0` ML, `0` swap:** **`N4_USDJPY_TICK_POST_GOTOBI_S`** (`09:55→15:00 JST` Short, `n_nights==0` đã assert): `n=325`, **`mean_bps=+2,86`, `med_bps=+2,93`, `win=56,9%`, `sh5=+0,90`, `p5=0,022`, `5/5` năm dương**, `noT3_5y=+0,59` (`3y: +0,93, p=0,059`). `PRE_GOTOBI_L`: `5y +0,36 (mean_bps=+0,03` vs control `-1,83, sh5=-1,73`), `3y +1,03 (p=0,035)`.
     - **Danh mục 100% tick thật (`2017–2019`, `corr = -0,10..+0,05`):**
       - `PORT 2` (`S1 MLP_RG + S2 RankIC`): `InvVol120d` `+1,49 / +1,30 / +1,11` (`p_sign=0,005/0,015/0,028`).
       - **`PORT 5`** (`S1 RankIC + S2 RankIC + N4_POST`): `EW/InvVol120d` **`+1,50..+1,51 / +1,34 / +1,17`** (`yr=[+1,67,+1,47,+1,50]`).
       - **`PORT 6`** (`S1 MLP_RG + S2 RankIC + N4_POST`): `InvVol120d` **`+1,70 / +1,55 / +1,39`**, `noT3=+1,44/+1,26/+1,07`, `yr=[+1,83,+1,88,+1,40]`, `p_sign=0,004/0,005/0,011`, **`blkShuf100 p_emp=0,0099/0,0198/0,0198`**.
       - **`PORT 7`** (`S1 MLP_RG + S2 RankIC + N4_PRE + N4_POST`): `InvVol120d` **`+1,85 / +1,71 / +1,58`**, `noT3=+1,59/+1,44/+1,29`, `yr=[+2,24,+1,64,+1,79]`, `p_sign=0,003/0,006/0,007`, **`blkShuf100 p_emp=0,0099/0,0099/0,0099`**.
   - **Xong thăm dò `M1–M3` (`0-swap` tick thật) + tái thiết kế Nhãn × ML × Quy tắc giao dịch (`2015–2019`, `research/notes/explore_zeroswap_rules_labels_ml_2015_2019.md`, parity `0,00e+00 R`, `60/60` test pass):**
     - `M1` (WMR London 16:00, 12/12 âm) & `M3` (Gold PM fix/COMEX, 6/6 âm) đã loại sạch. **`M2` (0 ML, 0 swap, `assert n_nights==0`) PASS:** `M2a_ECB_STMT_EU_30M_CONT` (`n=39, +2,86 bps, sh5=+0,81, p=0,028, 5/5+`), `M2b_NFP_EU_30M_FADE` (`n=59, +7,07 bps, w=62,7%, sh5=+1,03, p=0,017, 5/5+`). (Cận ngưỡng: `ECB_PRESS_60M_FADE +0,75`, `BOJ_SPK_60M_FADE +0,73`.)
     - **Nhãn/ML/Quy tắc:** `Y_PATH_SHARPE` & `Y_WINSOR_GAUSS` thắng rõ nhãn rời rạc (`binary/ternary/barrier`). **`S2 | PLS_1`** cực ổn định (`IC=+0,1366, gap=+0,18, sh=+1,09/+1,01/+0,93, p=0,033, yr=[+1,15,+1,15,+1,34]`; với **`R3_TB_20_10`** đạt **`+1,45/+1,36/+1,26, p=0,006, nT3=+1,14`**!). `S1 | MLP_RG`: `R5b_SWAP_ADJ` (`+0,95/+0,84/+0,73`), `R1_CONT_TANH` (`+1,46/+1,27/+1,08`, nhưng không giúp `RankIC`). `S2 | R4_LIM_015R` (`28%` fill): cải thiện cả 4/4 model (`RankIC +1,10→+1,47`).
     - **Danh mục 5 nhánh sạch (đã bỏ trùng NFP, 100% tick thật, `corr=-0,11..+0,13`, `blkShuf100 p_emp=0,0099`):** `CLEAN_5_BASE`: `EW +1,86/+1,71/+1,57`, `InvVol +1,84/+1,73/+1,62`; `CLEAN_5_PLS1`: `InvVol +1,91/+1,81/+1,71`; `CLEAN_5_SWAP_TB`: `EW +2,03/+1,90/+1,78`; `CLEAN_5_TANH`: `InvVol +2,11/+2,00/+1,88` (`TANH_LIM` *28% fill*: `EW +2,50/+2,35/+2,21`).
   - **Xong trial OOS `2020–2024`: `T00003`–`T00010` (`research/notes/trial_T00003_T00006_port5_oos_2020_2024.md`, `scripts/run_trial_port5_oos.py`, parity `0,000e+00 R`, holdout `2025+` mù 100%):**
     - `T00003`–`T00006` (`6180372`): có bug thiếu `if side_sel == 0: continue` khóa nhầm `busy[s]` → giữ nguyên append-only trong `trials.jsonl`.
     - **`T00007`–`T00010` (`6978030`, `fixes: T00003..T00006`, `dirty=false`) — TẤT CẢ TRƯỢT CỔNG `> 2,0`:** `T00007 BASE`: `InvVol(0/1/2×) = +0,10/-0,01/-0,11`; `T00008 PLS1`: `+0,00/-0,09/-0,19`; **`T00009 SWAP_TB`**: **`+0,44/+0,42/+0,39` (`EW +0,44/+0,39/+0,34`, `Frozen +0,48`)**; `T00010 TANH`: `-0,06/-0,17/-0,28`.
     - **3 nhánh SỤP ngoài mẫu (loại hẳn):** `S2_US_MACRO_H1d` (`IC +0,15→+0,01/-0,01`, `sh=-0,47/-0,62`), `M2a_ECB30` (`-0,43`), `M2b_NFP30` (`-0,10`), `S1 TANH` (`-0,29`).
     - **2 nhánh SỐNG SÓT 10 NĂM (`2015–2024`, tick thật, `corr ≈ 0,03`):**
       - **`N4_POST_GOTOBI_S`** (`USDJPY`, `0` ML, `0` swap): `OOS n=324`, **`+3,24 bps`, `w=54,0%`, `sh=+0,81` (`4/5+`)** — gộp **10 năm `n=649, +3,05 bps, med +2,58, w=55,5%, 8/10` năm bps dương (`9/10` R+)**.
       - **`S1_FX_H2d | MLP_RG | R5b_SWAP_ADJ`**: `OOS n=512`, **`+5,92 bps`, `w=55,9%`, `sh(0/1/2×) = +0,92/+0,94/+0,97` (`fee<$5k: +0,91`, `nT3=+0,73`, `3-seed: [+0,27,+1,18]`, `4/5+` `[+0,76,+1,87,-0,75,+0,46,+2,47]`)** — cần bóc tách bao nhiêu là **USD carry thuần** (`2022–2024`) vs tín hiệu MLP.
   - **Xong kiểm toán 10 năm (`2015–2024`) 2 cơ chế sống sót: `FX Swap-Adj / G10` & `Gotobi / Home-Session` (`research/notes/audit_fx_carry_g10_gotobi_2015_2024.md`, parity M1-vs-tick `0,999995`, holdout `2025+` mù 100%, `0` trial mới):**
     - **Trụ cột 1 (`FX2_MLP_SW`):** **không phải beta USD (`corr=+0,11` với `B4_LONG_USD`)**; cả 4/4 ô `(EURUSD/USDJPY × L/S)` đều dương `spot_0x`; cao nguyên `k∈[0,25..2,00]` (`k=0,5: Dev +0,50, OOS +0,91/+0,72/+0,93`; `k=1,0: Dev +0,48, OOS +1,29/+1,10/+1,36`; `Ridge k=0,5: OOS +0,82`). Mở rộng `FX7`/`FX10` & `XS2` đều sụp/loãng (`FX7 H2d MLP k=0,5: -0,05/-0,34/+0,12`; `XS2: -0,28..-1,54`).
     - **Trụ cột 2 (`Gotobi` & `G2`):** **`G1` cao nguyên rộng `13:00–16:00 JST`** (`10Y +2,52..+3,17 bps, sh=+0,61..+0,95, p=0,002–0,024`), lan sang **`EURJPY` (`+2,49 bps, p=0,029`)** & `GBPJPY` (`+2,44 bps`), **cuối tháng mạnh gấp đôi (`+5,14 bps, 8/10+`)**. `G2` (Breedon-Ranaldo) **bị loại** (`-1,05 bps, 1/10+`; chỉ `LDN_EURUSD_S +1,17 bps, p=0,066`).
     - **Danh mục 2 nhánh tick thật (`INT 1: FX2_MLP_SW_k0.50 + G1a_UJ_POST_1500_S`, `corr=+0,03`):** `InvVol120d`: `spot_0x` **`Dev +1,01 | OOS +1,21 (p=0,005) | 8Y +1,14 (p=0,001)`**, `markup_only` (**`-1,5%/năm` cả 2 chiều!**) **`+0,84 | +1,09 | +1,00 (p=0,004)`**, `cfd_1x` **`+0,93 | +1,23 | +1,13`**, **`7/8` năm dương `[+0,8,+0,7,+1,5,+1,9,+1,5,+1,3,-0,5,+1,8]`**.
   - **Xong bộ thí nghiệm xác suất chạm mốc giá `P(chạm ±mult·σ trong 2h/4h)` & ML phi định hướng (`2015–2019`, `research/notes/explore_barrier_prob_2015_2019.md`, tick thật `fill.py`, `assert rollovers==0`, `60/60` test pass):**
     - **Phần 1 (Calibration):** ML dự báo biên độ **`hit_any` CỰC TỐT** (`US_IDX H4h hit_any_0.5: AUC=0,863, BSS=+0,263`; `US_IDX H2h hit_any_1.0: AUC=0,800, BSS=+0,258`; `XAUUSD H2h hit_any_1.0: AUC=0,739, BSS=+0,153`; `FX H4h hit_any_1.0: AUC=0,710, BSS=+0,123`; `exh_0.5_1.5: AUC=0,61–0,66, BSS=+0,04..+0,07`). Ngược lại **`first_up_1.0` (chọn hướng) = tung đồng xu** (`AUC=0,497–0,528, BSS<0`).
     - **Phần 2 (Passive Limit Exhaustion, `48` cấu hình):** lọc ML giảm lỗ 70–85% (`FX H2h L75: -5,09→-0,53`, `XAUUSD H4h L75: -3,60→-0,47`), **nhưng `48/48` vẫn âm sau phí thật**.
     - **Phần 3 (Breakout/Fakeout `±0,75σ`):** `15/15` âm (`-0,08..-3,35`).
     - **Phần 4 (Risk ML trên `Gotobi` & `FX2_MLP_SW`):** lọc/scale theo `P_adv`/`P_tail` đều làm giảm Sharpe (`Gotobi +0,93→+0,33/+0,87`; `FX2 +0,95→+0,41/+0,83` dù `y_tail_mae125` đạt `AUC=0,632, BSS=+0,050`). Điểm phụ cố định: `Gotobi TP=0,8R/SL=1,5R` (`0` ML) tăng **`+0,93 → +1,06 (p=0,031, nT3=+0,92, 3/3+)`**.
   - **Xong khám phá đa tài sản bằng Simulator Tái Cân Bằng Liên Tục (`Δpos_t`, 49 mã sạch, `2015–2019`, `research/notes/explore_multiasset_continuous_2015_2019.md`, `pytest 94/94` pass, 0 đọc OOS `2020–2024` / holdout `2025+`):**
     - Module mới [`src/goldenforest/continuous_sim.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/continuous_sim.py) + [`tests/test_continuous_sim.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_continuous_sim.py) (đối chiếu scalar reference `< 1e-12`, zero-lookahead, buffer bất biến, 3 chế độ phí `fut_0x / cfd_mkp / cfd_real`, loại 5 mã lỗi split `VXX/AAPL/AMZN/MSFT/NVDA`). Parity liên tục vs rời rạc `M1 bid/ask`: **`corr = 0,99993–0,999999`**. Phát hiện bẫy spread ngoài giờ `15:55 NY` trên `UKGILTTRGBP` (`p90 = 162,8 bp`) và `USTBONDTRUSD` (`p90 = 117,6 bp, max 2.138,7 bp`); `BUNDTREUR/TLT/IEF` sạch (`max ≤ 5,8 bp`).
     - **Loại sạch toàn bộ factor cổ điển trên `2015–2019`:** TSMOM/Breakout (trừ `BTCUSD`), Cross-Sectional Momentum/Reversal (`20/20` âm/hoà), Calendar (`TOM/EOM4/EOM_REBAL/VRP/RP` chỉ beta hoặc âm), Slow-ML (`H=10/20/60d` trên `TIER_A_33`: `-0,41..-1,73`).
     - **2 ứng viên trực giao mới sống sót Dev (`0` ML):**
       - **`BTCUSD_T4_BRK_d10`** (`Donchian 20/60/120`, `2017-05..2019-12`): **`+1,40 / +1,35 / +1,30 (nT3=+0,87, p=0,017, corr vs BTC_BH=-0,020, 2018 bear=+0,40)`** (cảnh báo: `2,5` năm, `1` mã, spread `144 bp`).
       - **`PF_CORE3` (`Pre-FOMC 24h`: `USA30+XAUUSD+EURUSD`, `n=38`, `2015–2019`):** **`+1,17 / +1,13 / +1,09 (nT3=+0,84, p=0,0075, 5/5+ [+1,35,+1,66,+1,05,+1,01,+0,34])`** (cảnh báo: `EURUSD`/`XAUUSD` suy giảm `2015→2019`).
     - **Ghép danh mục trực giao Dev (`2017–2019`, `InvVol120d` đã sửa quy đổi đơn vị R vs `%`):** `INT 1`: `+1,04/+0,88/+0,97` → `INT 1 + PF_CORE3`: `+1,35/+1,21/+1,24` → `INT 1 + BTC_T4_BRK`: `+1,68/+1,53/+1,57` → **`INT 1 + PF_CORE3 + BTC_T4_BRK`: `+1,85/+1,72/+1,72 (nT3=+1,39, p=0,0025, blkP=0,0499, 3/3+)`**.
   - **Xong trial OOS `2020–2024`: `T00011`–`T00014` (`e980517`, `dirty=False`, `research/notes/trial_T00011_T00014_int1_btc_fomc_oos_2020_2024.md`, holdout `2025+` mù 100%):**
     - **CẢ 2 nhánh `0`-ML mới ĐỀU SỐNG SÓT OOS `2020–2024`**, nâng tổng số trụ cột trực giao (`|corr| ≤ 0,057`) lên **4 nhánh 8–10 năm**:
       - **`T00011 BTCUSD_T4_BRK_d10`** (`cfd_real = 10%/yr` mặc định): `OOS` **`+0,880 / +0,810 / +0,740`** (`nT3=+0,457, p=0,0525, corr_BH=+0,241, 2022 crash=-0,01`), **`7,5Y: +1,066 / +1,004 / +0,941`**.
       - **`T00012 PF_CORE3_PRE_FOMC_24H`** (100% tick thật, `USA30+XAUUSD+EURUSD`): `OOS` **`+0,764 / +0,720 / +0,649`** (`4/5+`, cả 3/3 mã dương), **`10Y: +0,963 / +0,919 / +0,867`** (`9/10+`).
     - **`T00013 PORT3` (`INT 1 + BTC`):** `InvVol120d = +1,445 / +1,298 / +1,372` (`p=0,0020`, `8Y=+1,442`) | `EW = +1,492 / +1,349 / +1,437` (`p=0,0015`, `8Y=+1,461`).
     - **`T00014 PORT4` (`INT 1 + PF_CORE3 + BTC`):** **`InvVol120d = +1,930 / +1,785 / +1,818` (`5/5+`, `nT3=+1,645`, `p=0,0005`, `CI95=[+0,93,+2,63]`, `8Y=+1,774`)** | **`EW = +1,651 / +1,512 / +1,534` (`nT3=+1,325`, `p=0,0005`, `CI95=[+0,64,+2,34]`, `8Y=+1,633`)**.
     - *Trạng thái cổng `> 2,0`:* tất cả `gate_pass = False` (sát nhất `T00014 InvVol120d = +1,818 / fut_0x +1,930`).
   - **Xong sàng lọc 5 họ `0`-ML trực giao mới (`Pillar 5–6`, `2015–2019`, `114` cấu hình, `research/notes/explore_pillar5_6_orthogonal_2015_2019.md`, `0` đọc OOS `2020–2024` / holdout `2025+`):**
     - **Loại sạch `111/114`:** KMW FX fixing reversals (`WMR16`, `ECB1415`, `NY10`, `Tokyo non-Gotobi`, `AUDJPY Gotobi`), LPS OV/RTH & Gold NY AM/PM, EIA Crude (`222` events), `8` Pairs MR, `FRI_PM_SAFE`, `BTC` session/weekend, `Pre-BoJ`, `Pre-NFP/PPI/Retail`, `FOMC Even-Week` (cận ngưỡng: `TUE_POSTDN_US_IDX3 +0,60, p=0,090`).
     - **2 ứng viên `0`-ML xuất sắc sống sót (đối chứng ngày thường cực mạnh, `max|corr| vs PORT4 ≤ 0,05`):**
       - **`F1a_PRE_ECB_24H_EU_EQ3_L`** (`DAX+ES50+CAC40`, `n=39`): **`+27,06 bp, sh=+1,31/+1,29/+1,27, nT3=+1,03, p=0,0020, 5/5+`** (đối chứng ngày thường `DAX +24,3 bp p=0,0044`, `ES50 +32,4 bp p=0,0002`, `CAC +29,7 bp p=0,0018`, lan sang cả `USA500 +15,0 bp p=0,0013`!).
       - **`F1c_PRE_CPI_XAUUSD_L`** (`XAUUSD`, `n=62`, **tick thật `corr=0,999899, sh_tick=+1,282`**): **`+18,10 bp, sh=+1,28/+1,25/+1,21, nT3=+0,94, p=0,0035, 4/5+`** (đối chứng `XAU +17,66 bp p=0,0033`, `XAG +17,84 bp p=0,0533`).
     - **Dev `2017–2019` lift:** `PORT4 +1,722` → `+ PRE_ECB`: **`InvVol +2,055 | EW +2,012`** → **`+ PRE_ECB + PRE_CPI_XAUUSD`: `InvVol +2,219 | EW +2,289`**.
     - Chờ Quang duyệt chạy **trial OOS `2020–2024` sạch (`T00015–T00018`)** cho `PRE_ECB`, `PRE_CPI_XAUUSD`, `PORT5` và `PORT6`.
   - **Xong trial OOS `2020–2024`: `T00015`–`T00018` (`84fd69c`, `dirty=False`, `research/notes/trial_T00015_T00018_port5_port6_oos_2020_2024.md`, holdout `2025+` mù 100%):**
     - **`T00015 PRE_ECB_24H_EU_EQ3_L`:** **SỤP OOS `-0,787 / -0,804 / -0,823`** (`DEUIDX -32,6 bp`, `ES50 -30,3 bp`, `FRAIDX -24,8 bp`, `10Y = -0,087`) — loại hẳn (bẫy QE `2015–2019`!). Kéo tụt `T00017 PORT5` (`InvVol +0,990 / EW +0,441`) và `T00018 PORT6` (`InvVol +1,102 / EW +0,629`; riêng `PRE_ECB` ăn `40,6%` risk và `-44,1%` PnL trong `PORT6 InvVol`).
     - **`T00016 PRE_CPI_XAUUSD_L` (100% tick thật, `0` ML):** **SỐNG SÓT XUẤT SẮC 10 NĂM!** `OOS (n=63): +10,90/+9,45 bp, sh = +1,013/+0,977/+0,888, nT3=+0,565, p=0,0250, 5/5 năm OOS+`, thắng ngày thường (`diff=+10,33 bp, p=0,0250`), trơ với độ trễ (`lat5s: +0,877`), **`10Y (n=125): +1,156 / +1,124 / +1,062 (9/10+)`**.
     - *Chẩn đoán mô tả hậu OOS (chỉ đọc, chưa ghi trial mới) — **5 trụ cột sống sót (`|corr| ≤ 0,057` cả 10 cặp):*** `FX2 + Gotobi + PF_CORE3 + BTC_BRK + PRE_CPI_XAU`:
       - `fut_0x`: **`InvVol +2,109 (8Y +2,101)` | `EW +1,900 (8Y +2,063)`**.
       - `cfd_mkp`: `InvVol +1,963 (8Y +1,962)` | `EW +1,755 (8Y +1,903)`.
       - `cfd_real`: **`InvVol +1,944 (5/5+, nT3=+1,779, p=0,0005, 8Y +1,943)` | `EW +1,748 (4/5+, nT3=+1,564, p=0,0005, 8Y +1,898)`**.
     - Đã tổng hợp toàn bộ phiên + đề xuất tối ưu sáng tạo Tầng 1/2/3 tại [`research/notes/session_handoff_2026-12-22.md`](file:///D:/Projects/golden-forest/golden-forest-extracted/research/notes/session_handoff_2026-12-22.md). Chờ Quang chọn hướng triển khai tiếp theo (gói nâng cấp Tầng 1+2 lên `T00019–T00022`, thử thêm Tầng 3, hoặc tải `ETHUSD/LTCUSD`).
   - **Xong lợi suất thực và COT cực đoan (2026-12-23, Dev `2015–2019`, 132 ô, `0` ML, `research/notes/explore_real_yield_cot_2015_2019.md`):**
     ÂM, đóng cả hai. Tốt nhất vàng L=20 `+0,50` (`p_family` 0,56, không có cao nguyên); rổ COT 7 mã âm 11/12 ô; `p_family` ≥ 0,51 mọi ô.
   - **Xong đấu giá trái phiếu và tuần đáo hạn quyền chọn (2026-12-23, Dev `2015–2019`, 60 ô, `0` ML, `research/notes/explore_auction_opex_2015_2019.md`):**
     lịch mới `research/calendar/treasury_auctions.csv`. Đấu giá 30 năm trên TLT đúng dấu 4/4 cửa sổ nhưng `n=35`, 2011–2016 không xác nhận: theo dõi.
     Tuần đáo hạn, mua chỉ số Mỹ: S&P `+0,59`, Nasdaq `+0,62`, Dow `+0,57`; S&P và Dow lặp lại ở 2011–2014; không trùng FOMC. Ứng viên yếu,
     chờ Quang duyệt chấm OOS (EW 3 chỉ số).
   - **Xong bản đồ ML (2026-12-23, 6 subagent, Dev tới 2019, không ghi trial):** MLP của FX2 chưa vượt nhãn dịch thời gian (p `0,12–0,22`); nhãn nhiều kỳ hạn
     không lặp lại ở 8 cặp G10, đóng; IC mô hình sự kiện không phải do chi phí nhưng chỉ `+0,02..+0,03`. MLP cần ít nhất 20 seed. Hướng kế tiếp: mô hình sự kiện gộp.
6–7. Chưa đến.

## Quyết định đã chốt (chi tiết trong PLAN)

- Bước giá cho quy tắc xuyên 1 tick: mặc định bước giá của dữ liệu; kiểm độ nhạy chỉ số 0,1/0,5/1 điểm, vàng
  0,01/0,05/0,1, FX 0,1/0,5/1 pip. Không dùng bước giá bằng spread.
- Cụm: 5 phút hoặc cùng tin (chính); 60 phút và theo ngày để kiểm độ nhạy.
- Khoảng tin cậy: stationary bootstrap theo ngày, khối trung bình 5 ngày; 1 và 20 ngày để kiểm độ nhạy.
- Chọn hướng: không có kiểm định riêng, đo bằng baseline B0 (đảo hướng theo cụm).
- Danh mục (cập nhật 2026-12-22): vẫn báo kèm số từng mã/nhánh (1 vị thế/mã/nhánh, 1R/lệnh); cho phép ghép bất kỳ danh mục đa mã/đa nhánh nào (trọng số cố định hoặc nhân quả, mỗi cách ghép là 1 trial).
- Walk-forward: cách train là cấu hình của trial, không chốt trước. Cố định: OOS 2020–2024 theo năm, chỉ dùng dữ
  liệu trước năm dự báo, purge theo horizon, không embargo, không tune trên OOS.
- Mọi lệnh đóng trước 15:59 NY kế tiếp, không vào lệnh 15:59–18:00 NY (`fill.flat_by`, `in_rollover`).
- **Cổng vào holdout (cập nhật 2026-12-22): danh mục bất kỳ có Sharpe OOS > 2**, tính trên lợi nhuận ròng theo ngày (đã trừ spread, phí, swap), ngày không lệnh = 0, √252, gộp 2020–2024, ở mức chi phí mặc định; báo kèm Sharpe từng năm và từng mã/nhánh; không yêu cầu hơn baseline.
- Baseline B0–B4 (B4: luôn Long, luôn Short) chỉ chạy cho trial qua cổng, ghi trong dòng trial; không phải trial.
- DSR, PBO chỉ để báo cáo; cổng công nhận kết quả là holdout.

## Đang chờ Quang

0. (2026-12-25) **Bỏ PRE_CPI khỏi danh mục?** Lỗ ở 2003–2011 và 2012–2014, chỉ lãi từ 2015. Đề xuất: bỏ.
1. ~~Duyệt tải nến phút 30 mã mới & FRED nhóm 12~~ — **đã duyệt và tải xong (2026-12-20, ~\$0,25).**
2. Tải tick DAX 2014–2024 (1–2 GB, < $0,20) để backtest DAX — chưa hỏi.
3. PLAN mục 7: nơi giao dịch thật (Dukascopy hay Darwinex Zero); có ghi tick MT5 và sentiment realtime liên tục
   không (cần VPS; nên bắt đầu sớm nếu muốn có cho holdout 2 từ 2027).
4. Holdout tháng 2026-12: tải mù sau khi hết tháng.
5. ~~Đóng băng 5 trụ cột với trọng số EW?~~ — **Quang từ chối (2026-12-23): vẫn đang phát triển tự do.** Còn chờ: hướng thăm dò kế tiếp.
6. (2026-12-23) Xác nhận hai chỗ lệch với PLAN: 4/5 trụ cột giữ lệnh qua rollover; "thăm dò tự do 2015–2024" so với PLAN 5.2.
7. (2026-12-23) Mục 3 có hạn: holdout 2 bắt đầu 2027-01-01, muốn có tick MT5 và sentiment thì phải bật ghi trước ngày đó. **Bỏ (2026-12-23), xem đầu file.**
8. ~~Duyệt sửa lỗi swap/phí vàng/lệnh cuối năm và chấm lại FX2~~ — **đã duyệt và chạy xong (2026-12-23, `T00019`–`T00020`).**
9. ~~Duyệt 2 trial tuần đáo hạn quyền chọn~~ — **Quang đồng ý hoãn (2026-12-23)**; mô hình gộp sau đó không ủng hộ nhánh này.

## Bản đồ repo

- `scripts/`: `fetch_dukascopy.py` (tick), `fetch_dukascopy_m1.py` (nến phút), `fetch_daily.py` (số liệu ngày),
  `build_m1_from_ticks.py`, `build_dxy.py`, `build_events.py` + `check_events.py` (lịch tin), `check_data.py` +
  `build_bad_days.py` (chất lượng), `describe_events.py` (mô tả 2015–2019), `commit_hash.py` (dấu thời gian OTS).
- `src/goldenforest/`: `seal`, `calendar` (XNYS, skip_day, is_bad_day), `ticks`, `fill`, `backtest`, `events`,
  `stats`, `trials`, `continuous_sim`, `daily_panel`, `event_window`, `factors`, `features`, `features_1m`,
  `gru_model`, `tick_micro_1m`, `us_open_panel`.
- Dữ liệu (không trong git): `data/dukascopy/` (tick), `data/dukascopy_m1/` (nến), `data/daily/`,
  `data/derived/` (m1_ticks, dxy_m1, quality, describe_*). Manifest trong `research/manifests/`.
- Môi trường: `.venv` (Python 3.12), `pip install -e ".[dev,fetch]"`; chạy với `PYTHONIOENCODING=utf-8`.
- Canopy (tham khảo feature, kết quả): `D:\Projects\canopy` (`src/tradebars/`, `research/trials.jsonl`).

## Lưu ý kỹ thuật

- Thư mục tháng trong bucket đánh số từ 0 (00 = tháng 1).
- `events.minute_mid` chọn nguồn theo từng tháng: nến dựng từ tick nếu có, không thì nến bucket (phút có quote).
- Volume Dukascopy là lượng chào ở giá tốt nhất, chỉ khá thật với FX (xem `features_proposal.md` mục 4).
- BoJ không có giờ cố định: `window_min = 180`, quy tắc phải tự phát hiện lúc ra tin.
- Cài pip_system_certs gây InsecureRequestWarning giả với boto3 (đã kiểm chứng thực vẫn xác thực cert); script đã tắt
  riêng cảnh báo đó.
