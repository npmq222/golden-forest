# Tổng hợp brainstorm feature & Red-Team Audit (2026-12-20)

Tổng hợp từ 4 subagent chạy song song trên dữ liệu **2015–2019** (0 đọc OOS 2020–2024, 0 đọc holdout 2025+, chỉ đọc tham khảo `canopy`).

---

## 1. Red-Team Audit — Các lỗi thật & artifact cần sửa trước khi nâng cấp feature

**Tin tốt:** Không có rò rỉ tương lai cứng (hard lookahead) về giá/thời gian trong `features.py`, `screen_features_2015_2019.py`, `cv_2015_2019.py`.

**Các vấn đề cần sửa (theo mức độ):**

| Mức | Vấn đề | Vị trí / bằng chứng | Cách sửa |
|---|---|---|---|
| **CRITICAL** | **`ev_sig60` (08:30–09:30 NY) méo mẫu số tại `C_us_open`** | 49,2% ngày `C_us_open` (614 ngày) có tin 08:30–09:29 (`ev_sig60` +22%, p95 +39%); `Spearman(1/ev_sig60, cost_R) = +0,491`. Thay bằng `slot20_abs_fwd`: `ev_d_adverse_ext_sig` **tăng mạnh hơn** trên US indices (`−0,0757 → −0,0865`, 5/5 âm; `adv/|d_ret| = −0,0820`), còn `ev_d_abs_sig` / `ev_d_ret_sig` giảm ~19–22% (nhưng vẫn dương trên US indices). **Phát hiện phụ:** trên US indices, ngày **không** có tin 08:30 (`n=1823`) có `mean(y_cont) = +0,179` (`clean +0,092`), ngày **có** tin (`n=1766`) là `−0,010` (`clean −0,020`). | Thêm mẫu số nhân quả **`slot20` realized vol** (20 lần cùng slot/family trước đó, `.shift(1)`) + cờ **`cal_has_0830_news_today`**; giữ `ev_sig60` riêng làm feature biến động pre-open (sửa chia `√gap_min`). |
| **CRITICAL** | **`gross − net = 0,22–0,27 R` ở `C_us_open` bị phóng đại 1,5–3×** | (1) Fold 2019 `cont_top` dồn **95,8% vào 3 chỉ số Mỹ** (2018: 81,5%); (2) `cost_T` lấy mean spread **08:30–09:30** (`USATECH` 4,06 bps vs **1,37 bps** lúc vào lệnh 09:35–09:40 — phóng đại 3,0×; `USA30` 1,7×; `USA500` 1,5×); (3) `ev_sig60` thấp làm phình `cost_R` (`0,214 → 0,153` trên US indices chỉ khi đổi sang `slot20`). | Tách riêng `US_indices` vs `FX/gold`; giữ `ms_spr_d_med` / spread tại `dec` thay vì spread 08:30–09:30; dùng `slot20` cho `cost_R`. |
| **HIGH** | **`C_tokyo` mất toàn bộ thứ Hai + null session + `prev_us_close` cũ** | `skip_day` lấy NY date (Chủ nhật) nên xoá sạch sáng thứ Hai JST; `st_eur_*`/`st_us_open30_range` 100% null, `st_asia_ret` 99,2% null (vì nến `09:00` JST khớp `asia_mask.any()` dù chỉ 1 bar); 5.667 dòng `ev_ny_hour >= 17` lấy US close ngày hôm trước (trễ 27h). | Dùng `trading_day(T)` cho `C_tokyo`, fallback `asia_mask.sum() < 30`, lấy US close mới nhất `close_ms <= T`. |
| **HIGH** | **Bug DST `C_london` và `st_eur_*`** | `ny_ms(d, 3, 0)` cứng làm 468/8.219 dòng (5,7%) rơi vào `07:00` London. | Dùng `LONDON = ZoneInfo("Europe/London")` mốc `08:00`. |
| **HIGH** | **Trùng timestamp `A_all` & đa kiểm định 10.287 phép thử** | 1.110 va chạm `(symbol, T)` (12,4%); gộp theo ngày `st_dist_prev_us_close` rơi từ `−0,050 → −0,012`; không có BH-FDR. | Khử trùng `(symbol, T)` hoặc trọng số `1/n_events_at_T`, tính SE theo cụm ngày + BH-FDR. |
| **HIGH** | **`cv_2015_2019.py` kẹt biên `alpha`, `daily_sharpe_mid`, đính chính note** | 61,4% fold chạm biên `alpha` (`10` hoặc `1e6`); Fold 2018 `C_us_open | y_cont | G1_ev` thực chất chọn **`alpha = 10`**, chỉ Fold 2019 chọn `1e6` (đã đính chính note cũ). `groupby("d")["pnl"].mean()` chia cả `pos == 0` (trên 2019 `C_us_open | y_cont`: mean tất cả dòng = `+0,477`, active-only = `−0,701`). | Mở rộng lưới `alpha`, tính PnL ngày chuẩn hoá `sum(pnl) / n_symbols` (không chia `pos==0`), báo kèm `active-only` và `all-day`. |
| **MEDIUM** | **Lỗi logic nhỏ trong `features.py`** | `fomc_dates` chưa lọc `scheduled == True` (rủi ro rò rỉ nếu năm 2020+ có cắt lãi suất đột xuất); `ms_impact_corr_48` vượt `[-1, 1]` (max `1,033`, 20 dòng); `xm_resid_sp_r60` nhân `beta` raw với `r60` chuẩn hoá `σ`; `xm_macro_risk_agree_d` tự so S&P với S&P; `st_overnight_gap == st_dist_prev_us_close` trước 09:30; `ev_d_flips` chia hằng 4 thay vì `len(nz)-1`; thiếu `tolerance` ở `join_asof`; `rank_mode` dồn null vào median. | Sửa toàn bộ trong bản `features.py` v2 trước khi chạy vòng CV mới. |

---

## 2. Đề xuất feature mới từ 3 nhánh (ưu tiên ít cột, ít đa cộng tuyến)

### Nhánh A — Vi cấu trúc từ raw tick (`data/dukascopy/`, 6 mã 2015–2019 = 4,25 GB, DAX thiếu tick)
Đo mẫu `2019-01`: `dt == 0` là **0,000%**; quote đổi **1 phía** chiếm `USA500` **77,9%**, `XAUUSD` **76,7%**, `EURUSD` 56,6%, `USATECH` 55,0%; **KHÔNG dùng `bid_vol/ask_vol` cho chỉ số Mỹ** (volume tượng trưng).
1. **`tk_d_adverse_ext_sig`** (tick-level cho `ev_d_adverse_ext_sig`, bắt quét ngược giữa phút trong 09:30–09:35 NY).
2. **`tk_d_drift_tstat`** (`log(m_dec/m_T) / √Σr_5s²`, kèm `tk_d_rv_expansion`) — đo SNR nội tại 5m, miễn nhiễm `ev_sig60`.
3. **`tk_quote_side_asym_d` / `tk_lift_vs_pull_d`** — OFI **không cần volume**: phân biệt nâng bid chủ động vs rút ask né lệnh.
4. **`tk_d_time_to_peak` + `tk_d_late_share`** — tách sóng đẩy giữ sát `dec` (`C_us_open`) vs spike sớm rồi xì (`A_*`/`B_shock`).
5. **`tk_break_hold_tw_d` & `tk_fakeout_flag_d`** — bẫy stop-hunt/failed auction qua biên `[T-30m, T]`.
6. Tiếp theo: `tk_d_er_5s`/`r2_lin`, `tk_d_underwater_tw`, `tk_d_jump_ratio` (BV), `tk_tick_imbal_d`/`run_len_asym_d`, `tk_spr_recovery_d`, `tk_rate_decay_d`/`burstiness_d`, `tk_pre_tension_ratio`, `tk_max_freeze_rel_d`, `tk_ac1_5s`/`vr_5s_60s`, `tk_perm_impact_ratio`, `tk_first30s_peer_align_d` (5s lead-lag NQ/SP/YM), và **riêng FX** (`EURUSD/USDJPY`): `tk_ofi_l1_d`, `tk_microprice_disp_late`.
- Kiến trúc nhanh: duyệt **1 pass theo file tháng** → lưu `data/derived/m1_micro/SYMBOL/YYYY-MM.parquet` + slice event trong RAM (~2–4 phút cho cả 6 mã 2015–2019).

### Nhánh B — 20 composite gọn từ 31 mã M1 mới + 5 chuỗi FRED nhóm 12
**Không** nhồi 31 mã thô vào `CORE_PEERS` (tránh thêm ~120 cột nhiễu). Gom thành **13 cột Tier-1 (2011/2012–2024)** + **7 cột Tier-2 (`xm2_*`, 2016/2017–2024, RTH-only)**:
- **Phòng bẫy kỹ thuật:** mask `|r_1m| > 0,15` cho cả `AAPL/NVDA/AMZN/MSFT` **lẫn `VXXUSUSD`** (reverse split + chuyển VXX→VXXB đầu 2019); neo `09:30` cho ETF/cổ phiếu Mỹ ở `C_us_open` bằng **mid-open nến `09:30–09:31`** (`close_ms = 09:31 <= dec`); chuẩn hoá `NFCI`/`STLFSI4` bằng **rolling z-score 156 tuần** (tránh rò rỉ chuẩn hoá toàn mẫu của FRED); không tạo chéo JPY trừ `USDJPY`.
- **Top 6 Tier-1 ưu tiên:** `xm_risk_fx_div_sp_rd`, `xm_carry_lead_sp_r15`, `xm_em_fx_resid_dxy_r60`, `xm_eu_stress_r60`, `dy_real_y10_chg5d` (`y10 − T10YIE`), `dy_finstress_chg4w` (`NFCI + STLFSI4`).
- **Tier-1 còn lại:** `xm_au_ag_r60`, `xm_cu_au_r1d`, `xm_brent_wti_r1d`, `xm_apac_vs_jp_r1d`, `dy_bei_5y_chg5d_z`, `dy_finstress_z3y`, `dy_epu_z` (lag +2d bảo thủ, cảnh báo revise lô).
- **Tier-2 ablation 2017+ (ưu tiên #7–8 cho `C_us_open`):** `xm2_megacap_div_nq_rd` (median 4 mã), `xm2_vxx_vs_sp_rd`, `xm2_sector_disp_rd`, `xm2_tech_vs_cyc_rd`, `xm2_gdx_vs_xau_rd`, `xm2_em_etf_vs_sp_rd`, `xm2_sov_rates_eq_r60` (BUND+DAX / GILT+FTSE).

### Nhánh C — Lịch dòng tiền, cấu trúc phiên, tương tác & bài học `canopy`
- **Lịch / fixing:** `cal_dst_mismatch_us_eu`, `cal_eom_signed_flow` (`EOM × [MTD_SP500 − bond_proxy]`, với `bond_proxy = -8 · Δy10_MTD`), `cal_eoq_signed_flow`, `cal_tom` (`[-2, +4]` ngày đầu tháng), `cal_min_to_wmr` (16:00 London), `cal_min_to_ny_cut` (10:00 NY — giữa `C_us_open H=60`!), `cal_is_gotobi`/`cal_min_to_nakane` (09:55 JST cho `USDJPY`), `cal_fomc_pre24h`/`cal_high_impact_in_hor`, `cal_has_0830_news_today`, đấu giá trái phiếu Mỹ 13:00 NY, proxy mùa báo cáo kết quả.
- **Cấu trúc ngày & tương tác:** `st_prev_clv`, `st_prev_range_atr20`, `st_gap_atr20`, `ev_d_gap_fill_frac`/`filled`, `st_dd_high_20d`/`range_pos_20d`, `VR(q)` (1m & 5m), skew/kurtosis, `ev_d_eff`, `ev_d_adverse_to_abs`, `ev_d_swept_prev_hilo`, tương tác `ev_d_ret_sig × ev_d_eff`, `× xm_macro_risk_agree_d`, `× (VR − 1)`, `× st_sigma_ratio`.
- **Bài học từ `canopy`:**
  1. Đổi từ Ridge tuyến tính sang **XGBoost/LightGBM (`rf`, `gbdt`, và `exit3` = `p_TP·m_TP + p_SL·m_SL + p_TO·g_TO`)** — trên `canopy`, linear gần như phẳng ở đuôi q95 trong khi `gbdt_symside`/`rf`/`exit3` dẫn đầu.
  2. **Meta-model gọn (~9 feature)** (`u`, `seed_sd`, `side`, `cost_total_sigma`, `sigma`, `ev_d_eff`, `xm_n_peers_shock_5m`, ...) dự báo `1[pnl_net_tick > 0]`.
  3. **Trọng số cụm `uniqueness × 1/max(N_open, 5)`** khi train để tin 08:30 kích 7 mã không chi phối.
  4. **Tách `US_indices` vs `FX/gold`**, thử cả tách Long/Short lẫn **`symside`**, trung bình ≥5 seed, chấm biến thể bằng **IC + lift q95** (ngưỡng `u` từ train) và **sớm chuyển sang `pnl_net` từ engine tick `fill.py`**.
  5. **Clustered MDA ngoài mẫu** (trên 176 cụm `|ρ|=0,80`) để cắt feature nhiễu thay vì nhồi cả 98 mã `xm_*`.

---

## 3. Lộ trình gọn tiếp theo (chờ tải xong 31 mã M1)

1. **Sửa sạch toàn bộ bug Critical/High/Medium** trong `features.py`, `screen_features_2015_2019.py`, `cv_2015_2019.py` (kèm thêm test DST, `C_tokyo`, `slot20`, `ms_impact_corr_48`, `scheduled==True`).
2. **Dựng module tick micro (`m1_micro` + event slices)** cho 6 mã 2015–2019 (Top 5–10 feature `tk_*`, 1 pass ~2–4 phút).
3. **Dựng 13 cột composite Tier-1** từ 31 mã mới + 5 chuỗi FRED nhóm 12 (+ kiểm tra tương quan UPGMA với 253 cột cũ, đảm bảo ít trùng) và **7 cột Tier-2** tách ablation 2017+.
4. **Dựng nhóm lịch/cấu trúc/tương tác ưu tiên** (`cal_has_0830_news_today`, `cal_eom_signed_flow`, `cal_min_to_wmr`, `cal_min_to_ny_cut`, `cal_dst_mismatch_us_eu`, `st_gap_atr20`, `ev_d_gap_fill_frac`, `ev_d_eff`, `ev_d_adverse_to_abs`, `st_prev_clv`, `st_prev_range_atr20`, `VR(q)`).
5. **Chạy lại CV 2015–2019** (tách `US_indices` vs `FX/gold`, thêm kiểm định `backtest.py` tick thật trên 2015–2019; tùy chọn cài `lightgbm`/`xgboost`/`scikit-learn` để thử `gbdt`/`rf`/`exit3`/`meta_xgb`).
