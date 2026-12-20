# HANDOFF (2026-12-20)

Bàn giao cho agent tiếp theo. Đọc `research/PLAN.md` trước (nguồn sự thật cho quy trình), rồi file này.

## Người dùng và cách làm việc

- Quang, nói tiếng Việt; trả lời bằng tiếng Việt.
- Agent tự lo toàn bộ git (commit, push, giữ worktree sạch); file nháp để ngoài repo (`D:\canopy_work\golden-forest`
  hoặc scratchpad). Commit kết thúc bằng `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Quyết định:** đưa từng mục một, mỗi lựa chọn kèm lý do và điểm yếu, nêu đề xuất; không dùng hộp chọn nhiều đáp án
  (AskUserQuestion). Quang muốn tự chọn lần lượt.
- "Cứ chạy lần lượt, bao giờ cần human thì báo": tự làm phần không cần quyết định; dừng hỏi khi cần chọn hướng
  nghiên cứu, tốn tiền, hoặc tải dữ liệu mới.
- **Mọi khoản tốn tiền (tải S3, dịch vụ) phải được duyệt kèm số tiền.**
- Quang không muốn quy trình bị chốt cứng kiểu pre-registration (lý do canopy không xuất bản được): thăm dò tự do
  trên miền phát triển, chỉ cố định luật chống rò rỉ và cổng.
- Chạy trial tốn tài nguyên: làm hết những gì làm được trên miền tune 2015–2019 trước (không phải trial).

## Bí mật và giới hạn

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
4. Engine và công cụ — xong: `fill.py` (khớp lệnh trên tick, có simulator tham chiếu), `backtest.py`, `trials.py`
   (sổ trial chỉ ghi thêm), `stats.py` (cụm, bootstrap), `events.py` (cú sốc họ B), `ticks.py`. 30 test qua.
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
     - **Cao nguyên rộng ở `d=5, H ∈ {60, 120, 240}`** (và dương cả ở `d=15, H=60/240`; `d=1` nhiễu).
     - Mạnh và cân bằng nhất ở **`d=5, H=120`** (09:35–11:35 NY, **cả 4 model, cả 3 chỉ số Mỹ, cả Long lẫn Short đều dương cả 2018 & 2019**): `rf` (10s) Sharpe **+2,81 / +1,23** (`sh3` `[+2,44..+3,10]` / `[+0,96..+1,45]`, `USA30 +2,01`, `USATEC +1,17`, `USA500 +1,57`); `ridge_z_t1` **+1,41 / +1,59** (cả 3 mã `+1,01..+1,42`, không chạm biên `alpha`).
     - **`d=5, H=240`** còn cao hơn: `ridge_z_t1` **+3,05 / +1,62** (`USA30 +1,77`, `USATEC +1,41`, `USA500 +2,36`).
     - Thực thi bền vững: `market` >> `limit 60s` (adverse selection), không nhạy phí (`37,5` vs `52,5/M`), không nhạy trễ (`1s..5s`), không nhạy bước giá (`0,001..1,0`); `time ≥ sl1_notp ≈ tp3_sl1 > tp2_sl1 >> tp1_sl1`.
   - Lưu ý: chat chỉ làm việc trên `golden-forest` (chỉ đọc `canopy` để tham khảo).
   - **Đang chờ Quang duyệt:** đóng băng 3 ứng viên gọn (`d=5, H=120 rf`, `d=5, H=120 ridge_z_t1`, `d=5, H=240 ridge_z_t1`, `time` exit, `market` entry) để chạy **trial OOS 2020–2024 đầu tiên** ghi vào `research/trials.jsonl` (0 đụng holdout 2025+).
6–7. Chưa đến.

## Quyết định đã chốt (chi tiết trong PLAN)

- Bước giá cho quy tắc xuyên 1 tick: mặc định bước giá của dữ liệu; kiểm độ nhạy chỉ số 0,1/0,5/1 điểm, vàng
  0,01/0,05/0,1, FX 0,1/0,5/1 pip. Không dùng bước giá bằng spread.
- Cụm: 5 phút hoặc cùng tin (chính); 60 phút và theo ngày để kiểm độ nhạy.
- Khoảng tin cậy: stationary bootstrap theo ngày, khối trung bình 5 ngày; 1 và 20 ngày để kiểm độ nhạy.
- Chọn hướng: không có kiểm định riêng, đo bằng baseline B0 (đảo hướng theo cụm).
- Danh mục: chấm từng mã trước (1 vị thế/mã, 1R/lệnh); ghép danh mục sau.
- Walk-forward: cách train là cấu hình của trial, không chốt trước. Cố định: OOS 2020–2024 theo năm, chỉ dùng dữ
  liệu trước năm dự báo, purge theo horizon, không embargo, không tune trên OOS.
- Mọi lệnh đóng trước 15:59 NY kế tiếp, không vào lệnh 15:59–18:00 NY (`fill.flat_by`, `in_rollover`).
- **Cổng vào holdout: Sharpe OOS > 2**, tính trên lợi nhuận ròng theo ngày của hệ trên một mã, ngày không lệnh = 0,
  √252, gộp 2020–2024, ở mức chi phí mặc định; không yêu cầu hơn baseline.
- Baseline B0–B4 (B4: luôn Long, luôn Short) chỉ chạy cho trial qua cổng, ghi trong dòng trial; không phải trial.
- DSR, PBO chỉ để báo cáo; cổng công nhận kết quả là holdout.

## Đang chờ Quang

1. Duyệt tải nến phút khoảng 30 mã mới (2011–2024, 2–3 GB, < $0,40) và các chuỗi FRED nhóm 12
   (`features_proposal.md` mục 5). Câu hỏi đã hỏi, chưa trả lời.
2. Tải tick DAX 2014–2024 (1–2 GB, < $0,20) để backtest DAX — chưa hỏi.
3. PLAN mục 7: nơi giao dịch thật (Dukascopy hay Darwinex Zero); có ghi tick MT5 và sentiment realtime liên tục
   không (cần VPS; nên bắt đầu sớm nếu muốn có cho holdout 2 từ 2027).
4. Holdout tháng 2026-12: tải mù sau khi hết tháng.

## Bản đồ repo

- `scripts/`: `fetch_dukascopy.py` (tick), `fetch_dukascopy_m1.py` (nến phút), `fetch_daily.py` (số liệu ngày),
  `build_m1_from_ticks.py`, `build_dxy.py`, `build_events.py` + `check_events.py` (lịch tin), `check_data.py` +
  `build_bad_days.py` (chất lượng), `describe_events.py` (mô tả 2015–2019), `commit_hash.py` (dấu thời gian OTS).
- `src/goldenforest/`: `seal`, `calendar` (XNYS, skip_day, is_bad_day), `ticks`, `fill`, `backtest`, `events`,
  `stats`, `trials`.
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
