# Feature, IC, gom cụm và CV có purge trên 2015–2019 (không phải trial)

Ngày 2026-12-20. Toàn bộ chỉ dùng dữ liệu **2015–2019** (0 dòng OOS 2020–2024, 0 dòng holdout). Chưa ghi trial nào vào `research/trials.jsonl`.

## 1. Dữ liệu và module đã dựng

- Module: `src/goldenforest/features.py` (test nhân quả `tests/test_features.py`, 36/36 test pass).
  - Hợp đồng thời gian: mọi nến phút có `ts_ms` là đầu phút (`[ts_ms, ts_ms + 60s)`), nên đóng ở `close_ms = ts_ms + 60_000`. Feature tại `T` chỉ đọc `close_ms <= T`; feature phản ứng trong `(T, dec]` và số liệu ngày chỉ đọc `close_ms <= dec` / `available_ms <= dec`. Bỏ `putcall.parquet` (dừng 2019-10-04).
  - Kết quả dựng (`scripts/screen_features_2015_2019.py`, `d = 5`, `H = 60`): **43.770 dòng × 253 feature** (loại `year` và cột meta): `st` (41), `ib` (29, từ `tradebars.interbar`), `ev` (18), `ms` (13), `xm` (119), `dy` (21), `cal` (9), `hist` (3).
  - Số dòng theo họ × năm ổn định, riêng `C_tokyo` thiếu chỉ số Mỹ/DAX ở năm 2016–2017 do thưa quote trong 1 giờ trước 09:00 JST (không qua ngưỡng 40 phút nến): FX/vàng vẫn đủ ~193 ngày/năm.
  - Chi phí/R trung vị (`cost_T / (ev_sig60 · √60)`, thận trọng vì dùng `σ` trước sự kiện): `B_shock` 0,074, `A_eia` 0,076, `A_fomc` 0,100, `C_us_open` 0,118, `A_other` 0,123, `A_cpi` 0,143, `A_nfp` 0,143, `A_ecb` 0,149, `C_london` 0,179, `C_tokyo` 0,272. Theo mã: `EURUSD` 0,069, `USDJPY` 0,077, `DEUIDXEUR` 0,086, `USA30` 0,145, `XAUUSD` 0,162, `USA500` 0,206, `USATECH` 0,222.
  - Feature khuyết > 20%: các mã phụ bắt đầu 2017–2018 (`xm_spy/qqq/iwm/tlt` 87–92%, `xm_rut` 83%, `xm_ust` 78%, `xm_btc` 47%), `st_us_open30_range` (80%, chỉ có sau 10:00 NY), cờ phiên (`ev_session_*` 28–64%), và các feature liên thị trường 1 giờ/1 ngày theo giờ giao dịch (`xm_stoxx/hsi/dax/sp` 20–36%).
  - **Lỗi nhỏ phát hiện ở script cũ `scripts/describe_events.py` (dòng 82):** `np.searchsorted(ts, T, "right") - 1` so `T` với `ts` (đầu phút) nên có thể lấy nến `[T, T+60s)` (lệch 1 phút). `features.py` đã dùng `close_ms <= T` chuẩn; cần lưu ý nếu chạy lại `describe_events.py`.

## 2. Gom cụm feature tương quan (không nhãn, 2015–2019)

Liên kết trung bình (UPGMA) trên `1 - |Spearman ρ|`, giống `canopy` `feature_clusters_e8.py` (chọn medoid ưu tiên `mean |ρ|` lớn, `null_share` nhỏ, rồi tên):

| Ngưỡng `|ρ|` | Số cụm (trên 253 feature) |
|---|---|
| 0,95 | 221 |
| 0,90 | 207 |
| 0,80 | 176 |
| 0,70 | 150 |

File chi tiết: `data/derived/feature_clusters_2015_2019.csv` (ngoài git).

## 3. IC theo hạng (Spearman) và độ ổn định 5 năm (2015–2019)

Chấm trên hai mục tiêu (trung điểm, chưa khớp lệnh tick):
- `y_raw`: lợi nhuận có dấu Long/Short theo đơn vị `R = ev_sig60 · √60`.
- `y_cont`: `side_dir · y_raw` (tiếp diễn > 0, đảo chiều < 0; các feature có hướng được nhân `side_dir`, đánh dấu `__al`).

**Các tín hiệu nhất quán cả 5/5 năm nổi bật:**
- Gộp toàn bộ × `y_raw`:
  - `xm_sp_r60`: IC −0,0210 (5/5 năm âm, `t_yr` = −3,93; **âm trên cả 7/7 mã**: S&P −0,025, NQ −0,032 [5/5], Dow −0,022, DAX −0,020, USDJPY −0,026 [5/5], vàng −0,009, EUR −0,007) — đảo chiều ngắn hạn sau nhịp tăng 1 giờ của S&P.
  - `xm_dow_r60` −0,0197, `xm_nq_r60` −0,0180, `xm_sp_r1d` −0,0173, `xm_stoxx_r60` −0,0131 (đều 5/5 âm).
  - `ib_even_better_sine_wave` −0,0143 (5/5 âm, `t_yr` = −4,39), `dy_cot_ty10_z3y` −0,0149 (5/5 âm, mạnh trên chỉ số Mỹ/DAX/JPY, gần 0 trên vàng/EUR).
- Theo họ lớn:
  - **`C_us_open`** (`n ≈ 8.400`):
    - `y_raw`: `xm_sp_rd` +0,0454, `xm_nq_rd` +0,0443, `ev_d_ret_sig` +0,0373, `xm_stoxx_rd` +0,0370, `ms_tick_imbal_d` +0,0350 (đều 5/5 dương).
    - `y_cont`: `ev_d_adverse_ext_sig` **−0,0566** (5/5 âm, −0,082 đến −0,019), `xm_sp_rd__al` +0,0450, `ev_d_abs_sig` +0,0365, `xm_macro_usd_agree_d` −0,0377 (đều 5/5 cùng dấu).
    - Quan trọng: `ev_d_ret_sig` dương trên cả 4 chỉ số (`SP +0,028, NQ +0,029, Dow +0,015, DAX +0,015`) nhưng **âm trên vàng (`−0,021`) và gần 0 trên FX** → gộp chung 7 mã sẽ triệt tiêu lẫn nhau.
  - **`A_all`** (`n ≈ 8.900`): `ib_lvl_super_smoother_128` −0,0515, `st_dist_prev_us_close` −0,0501, `st_mom_144` −0,0494, `ib_lvl_decycler_128` −0,0439, `st_overnight_gap` −0,0432, `cal_month_end` −0,0502, `ev_d_flips` −0,0458 (đều 5/5 âm) — giá có xu hướng đảo chiều so với đà trước tin, và nhịp đầu giằng co (`ev_d_flips` cao) hoặc cuối tháng hay bị hút ngược.
  - **`B_shock`** (`n ≈ 14.120`): `y_cont` có `st_sigma_ratio` +0,0345, `st_sig_ratio_1h_5d` +0,0296 (dương 5/5: biến động cao → tiếp diễn), `st_cost_sig60` −0,0275, `xm_nq_r1d__al` −0,0263 (âm 5/5).
  - Các họ `A_nfp / A_cpi / A_fomc / A_ecb` riêng lẻ chỉ có ~50–80 ngày độc lập → IC đỉnh ±0,15–0,21 rất dễ nhiễu chọn lọc, không kết luận đơn lẻ.

## 4. CV có purge trong 2015–2019 (`scripts/cv_2015_2019.py`)

Hai fold có purge chặt (`y_exit_ms < 2018-01-01` → kiểm 2018; `y_exit_ms < 2019-01-01` → kiểm 2019). Mô hình tuyến tính Ridge (L2, chuẩn hoá z hoặc rank, chọn `alpha` bằng CV lồng bên trong tập train; `R0.8` gom cụm lại chỉ trên tập train). Tổng 624 dòng fold (`data/derived/cv_2015_2019.csv`).

**Bảng tóm tắt các cấu hình nổi bật (IC dương ở cả 2018 và 2019; Sharpe proxy = trung điểm trừ `cost_T`, chưa phải backtest tick):**

| Họ | Mục tiêu | Mô hình | Tập feature (#) | IC 2018 | IC 2019 | IC TB | Sharpe proxy TB |
|---|---|---|---|---:|---:|---:|---:|
| **`C_us_open`** | `y_raw` | `ridge_z` | `G1_ev` (12) | **+0,0595** | **+0,0436** | **+0,0515** | **+0,58** |
| **`C_us_open`** | `y_raw` | `ridge_rank` | `G1_ev` (12) | +0,0262 | +0,0284 | +0,0273 | **+0,87** |
| **`C_us_open`** | `y_cont` | `ridge_z` | `G1_ev` (12) | +0,0591 | +0,0195 | +0,0393 | **+0,45** |
| **`C_us_open`** | `y_cont` | `ridge_rank` | `G1_ev` (12) | +0,0710 | +0,0132 | +0,0421 | +0,19 |
| `A_all` | `y_raw` | `ridge_z` | `G4_xm_core` (98) | +0,0292 | +0,0389 | +0,0341 | −1,88 |
| `A_all` | `y_cont` | `ridge_z` | `G4_xm_core` (98) | +0,0564 | +0,0303 | +0,0434 | −0,35 |
| `A_all` | `y_cont` | `ridge_z` | `base_1_2_4` (156) | +0,0273 | +0,0400 | +0,0337 | −0,18 |
| `B_shock` | `y_raw` | `ridge_z` | `G5_dy` (21) | +0,0189 | +0,0184 | +0,0187 | −0,56 |
| `B_shock` | `y_cont` | `ridge_z` | `G2_st` (41) | +0,0016 | +0,0220 | +0,0118 | −1,35 |

**Tách chiều và tách mã trên cấu hình tốt nhất (`C_us_open | G1_ev | ridge_z`):**
- `y_raw` (Long/Short ở phân vị 90% / 10%):
  - 2018: Long gross +0,270 R (**net +0,046 R**), Short gross +0,384 R (**net +0,217 R**), Sharpe proxy +0,94.
  - 2019: Long gross +0,319 R (**net +0,068 R**), Short gross +0,202 R (**net −0,014 R**), Sharpe proxy +0,21.
  - IC theo mã (2018 / 2019): `USA500` +0,014 / +0,109, `USATECH` +0,117 / +0,093, `USA30` +0,102 / +0,019, `DEUIDXEUR` +0,065 / +0,148, `XAUUSD` +0,070 / +0,011, `USDJPY` +0,084 / +0,028; riêng `EURUSD` **−0,094 / −0,034**.
- `y_cont`:
  - 2018: Tiếp diễn gross +0,436 R (**net +0,183 R**), Đảo chiều gross +0,205 R (net +0,017 R).
  - 2019: Tiếp diễn gross +0,540 R (**net +0,267 R**), Đảo chiều gross −0,026 R (net −0,171 R).
  - IC theo mã (2018 / 2019): `USA500` **+0,076 / +0,101**, `USATECH` **+0,076 / +0,181**, `USA30` **+0,218 / +0,035**, `DEUIDXEUR` −0,039 / +0,017; ngược lại **`XAUUSD` −0,072 / −0,087** và **`EURUSD` −0,061 / −0,044**.
- **Hệ số Ridge (`C_us_open | y_cont | G1_ev`, Fold 2018 chọn `alpha = 10`, Fold 2019 chọn `alpha = 1e6` — đã đính chính sau red-team audit; các hệ số dưới đây là của Fold 2019):**
  - `ev_d_adverse_ext_sig` −0,00076, `ev_d_ret_sig` / `ev_d_abs_sig` +0,00071, `ev_d_max_ext_sig` +0,00063, `ev_d_z` +0,00060, `ev_d_range_sig` +0,00044, `ev_d_retrace` −0,00031, `ev_d_flips` −0,00022.
  - Ý nghĩa kinh tế rất gọn: ở giờ mở phiên Mỹ 09:30–09:35 NY, **nếu 5 phút đầu đi mạnh và sạch (ít quét ngược, ít hồi, ít đảo chiều), chỉ số Mỹ tiếp diễn trong 60 phút tiếp theo**; vàng/EURUSD ngược lại có xu hướng bị hút lại.
  - Lưu ý về `cost_R` ở `C_us_open`: phần chênh `gross - net` trên nhóm decile lên tới 0,22–0,25 R (cao hơn trung vị 0,118 R) vì `G1_ev` chia cho `ev_sig60` trước mở phiên; những ngày `ev_sig60` trước 09:30 rất thấp tạo ra `ev_d_ret_sig` lớn đồng thời làm `cost_T / (ev_sig60 · √60)` bị phóng đại. Cần kiểm tra thật trên `backtest.py` (engine tick) khi lên trial.

**Cảnh báo về `A_all`:**
- Tuy `A_all | y_cont | G4_xm_core` có IC dương 2/2 fold trên 6/7 mã (trừ `USDJPY` 2019), mô hình chọn `alpha = 1000` (ít co hơn nhiều) và đặt trọng số ngược dấu lớn trên các mã liên thị trường (`xm_ftse_rd +0,087`, `xm_dax_rd −0,080`). `long_net_R` và `cont_net_R` đều biến thiên mạnh, Sharpe proxy vẫn âm (−0,35 đến −1,88). **Chưa đủ ổn định để coi là edge đã xác nhận.**

## 5. Kết luận cho bước tiếp theo

- **Ứng viên sáng giá nhất để lên hướng nghiên cứu kế tiếp (vẫn kiểm trong 2015–2019 trước khi đụng OOS):**
  - **`C_us_open` tách riêng nhóm chỉ số Mỹ** (`USA500`, `USATECH`, `USA30`, kèm `DEUIDXEUR` kiểm riêng), tập feature gọn `G1_ev` (+ thử thêm `xm_sp_rd` / `ms_tick_imbal_d`), mô hình tuyến tính mạnh tay regularize **và** thử thêm GBDT/XGBoost (cần cài `xgboost`/`lightgbm`/`scikit-learn` nếu muốn giống canopy).
  - Kiểm `C_us_open` trên `d ∈ {1, 5, 15}` và `H ∈ {15, 60, 240}` trong 2015–2019, và kiểm mô phỏng khớp lệnh tick (`backtest.py`) trên 2015–2019 để đo chi phí thực và tỷ lệ chạm TP/SL (vẫn chưa phải trial OOS).
- **`B_shock`, `C_london`, `C_tokyo`, `ALL`:** tín hiệu tuyến tính quá yếu so với chi phí ở bộ cấu hình mặc định `d=5, H=60`. Để lại sau (hoặc chỉ thăm dò lại khi tách riêng từng nhóm tài sản / dùng mô hình phi tuyến / sự kiện mở rộng).
- **`A_all`:** nên giữ tách riêng với chỉ số vs FX, ưu tiên feature gọn (`ev_d_flips`, `cal_month_end`, `ib_lvl_super_smoother_128`, `st_dist_prev_us_close`) thay vì 98 mã liên thị trường.
