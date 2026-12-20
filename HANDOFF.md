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
   - Xong: mô tả 2015–2019 (`research/notes/describe_2015_2019.md`): không có lợi thế vô điều kiện; biến động 3–25
     lần chi phí; hướng gần như ngẫu nhiên → cần feature. (Lưu ý: `scripts/describe_events.py` dòng 82 dùng
     `searchsorted(ts, T, "right") - 1` so với `ts` đầu phút, lệch 1 phút so với `close_ms <= T`.)
   - Xong (2026-12-20, `research/notes/features_ic_cv_2015_2019.md`):
     - (a) `src/goldenforest/features.py` (253 feature: `ev_`, `st_`, `ib_`, `ms_`, `xm_`, `dy_`, `cal_`, `hist_`,
       `close_ms <= T` / `dec_ms`, `available_ms <= dec_ms`, bỏ `putcall`, tách riêng `attach_targets`) +
       `tests/test_features.py` (36/36 test qua).
     - (b) `scripts/screen_features_2015_2019.py`: IC theo hạng và gom cụm trên 43.770 dòng 2015–2019
       (`|ρ| = 0,95/0,90/0,80/0,70` → `221/207/176/150` cụm).
     - (c) `scripts/cv_2015_2019.py`: CV có purge 2 fold (2018, 2019). Nổi bật nhất là **`C_us_open` + `G1_ev`
       (12 feature phản ứng)**: `y_raw` `ridge_z` IC +0,060 / +0,044 (Sharpe proxy +0,58), `ridge_rank` Sharpe
       proxy +0,87; `y_cont` mạnh trên 3 chỉ số Mỹ (`SP +0,076/+0,101`, `NQ +0,076/+0,181`, `Dow +0,218/+0,035`),
       ngược dấu ở vàng/EURUSD. `A_all` IC dương 2/2 fold nhưng Sharpe proxy âm; `B_shock`/`C_london`/`C_tokyo` yếu.
   - Đề xuất feature và mã mở rộng: `research/notes/features_proposal.md`.
   - Tiếp theo trước khi lên trial OOS: tách riêng nhóm chỉ số Mỹ (so với FX/vàng), thử `C_us_open` (`G1_ev` gọn
     + `xm_sp_rd` / `ms_tick_imbal_d`) trên `d`, `H` và khớp lệnh tick (`backtest.py`) trong 2015–2019; hỏi Quang
     có muốn cài `scikit-learn`/`lightgbm`/`xgboost` để thử GBDT giống canopy và có duyệt tải dữ liệu mới không.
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
