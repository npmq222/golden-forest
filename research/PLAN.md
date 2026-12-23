# Kế hoạch nghiên cứu golden-forest

**Bản làm việc 0.2, 2026-12-19.** Đây là tài liệu sống: sửa thẳng khi nghiên cứu cho thấy cần đổi, không ghi "sai lệch".
Đây không phải bản đăng ký. Bản đăng ký là văn bản xác nhận viết ở bước 6 của mục 6.

## 0. Nguyên tắc

1. **Thăm dò tự do, xác nhận khoá muộn.** Chỉ khoá sớm hai thứ, trong seal (`research/holdout_seal.json`): miền ngày
   holdout và quy tắc giữ mù dữ liệu holdout. Seal không ghi nguồn dữ liệu hay phương pháp. Sự kiện, feature, horizon,
   mô hình, luật giao dịch và sizing đều được thăm dò tự do trên miền phát triển.
2. **Đếm mọi lần thử, cổng là holdout.** Mỗi biến thể được chấm trên OOS ghi một dòng vào `research/trials.jsonl`
   (chỉ ghi thêm), để bài báo cáo trung thực N, DSR và PBO. DSR (và SR0) không làm cổng chặn. Cổng vào holdout:
   Sharpe OOS > 2 (mục 5.3). Cổng để công nhận kết quả là holdout.
3. **Engine trước kết quả.** Trước lần chấm OOS đầu tiên, simulator khớp lệnh phải qua đối chiếu với một bản tham chiếu
   viết độc lập và các test tính chất.
4. **Đăng ký ở cuối.** Trước khi mở holdout, viết một văn bản xác nhận ngắn: hệ nào, kiểm định nào, ngưỡng, N. Đóng dấu
   OpenTimestamps và đăng ký OSF. Mở rồi thì không chạy lại; lỗi tìm ra sau đó báo kèm như erratum.
5. **Tái lập ở mức kết luận, đo bằng nhiễu seed.** Hai máy khác nhau cho tín hiệu từng dòng khác nhau, nhất là ở đuôi
   điểm cao (canopy: tương quan hạng 0,992–0,995 với cùng đầu vào, 6,5–8,9% số dòng top 10% đổi), nên không so tín hiệu
   từng dòng hay hash model.
   - Mọi kết luận dựa trên trung bình nhiều seed, báo kèm dải seed (min–max trên các tổ hợp seed).
   - Lần chạy lại tái lập được khi các chỉ số đánh giá (IC, lift q95, lợi nhuận theo ngày) nằm trong dải seed của lần
     gốc. Khác biệt nằm trong dải seed không phải là phát hiện.
   - Mọi lần chạy ghi commit code, manifest dữ liệu (sha256), seed và môi trường (CPU/GPU, hệ điều hành, phiên bản
     thư viện), để giải thích khi có lệch.
   - Holdout: lưu mọi model đã fit cùng dự đoán của chúng và băm các file đó; kiểm định chấm trên chính các file này.
     Khác máy không làm lần chạy mất hiệu lực.

## 1. Dữ liệu

**Nguồn chính:** kho dữ liệu chính thức của Dukascopy trên S3, `s3://cfg-public-proper-wallaby` (eu-west-1, Requester
Pays: người tải trả phí request và đường truyền, khoảng vài chục cent cho toàn bộ dữ liệu dưới đây; tài liệu:
wiki.dukascopy.com/en/development/data-export). Khoá AWS chỉ đọc nằm trong biến môi trường
`DUKASCOPY_S3_ACCESS_KEY_ID`, `DUKASCOPY_S3_SECRET_ACCESS_KEY`. Darwinex bị bỏ làm nguồn: lịch sử MT5 của gói Zero futures
quá mỏng cho miền phát triển (ES chỉ có quote thật từ 2025) và không có quyền FTP tick.

Cấu trúc bucket (kiểm 2026-12-19): `SYMBOL/YYYY/MM/...`, **tháng đánh số từ 0** (`00` = tháng 1; wiki ghi sai là từ 1).
Mỗi ngày có `DD_ticks.bi5` và thư mục `DD/` chứa nến phút, giờ, ngày cho `BID` và `ASK`. File nén LZMA, bản ghi
big-endian; giá là số nguyên, chia cho hệ số của từng mã (chỉ số, vàng, dầu, JPY: 10³; EURUSD, AUDUSD: 10⁵; BTC: 10).
Ngày không có file tick là ngày không có quote. Nến có đủ 1440 phút mỗi ngày; nến volume 0 là nến lấp, lặp giá cũ.

**Mã giao dịch: tick bid/ask** (`scripts/fetch_dukascopy.py`):

| Mã | Chỉ số | Có tick từ | Tick 2011–2024 |
|---|---|---|---|
| `USA500IDXUSD` | S&P 500 | 2011-09 | 154 triệu |
| `USATECHIDXUSD` | Nasdaq-100 | 2011-09 | 533 triệu |
| `USA30IDXUSD` | Dow Jones | 2011-09 | 373 triệu |
| `XAUUSD` | Vàng | 2011-01 | 531 triệu |
| `EURUSD` | EUR/USD | 2011-01 | 366 triệu |
| `USDJPY` | USD/JPY | 2011-01 | 341 triệu |
| `DEUIDXEUR` | DAX (chỉ 2011-09 → 2013-12, để dựng nến) | 2011-09 | |

Mật độ tick tăng mạnh từ 2015 và đổi theo năm (S&P 500 thưa hơn hẳn hai mã kia); phải kiểm trước khi dùng mật độ tick
làm feature. Mỗi tick là một lần đổi giá tốt nhất (thời điểm mili giây UTC, bid, ask, khối lượng hai phía), không phải
trade.

**Mã feature: nến 1 phút bid/ask** (`scripts/fetch_dukascopy_m1.py`; có quote từ 2011-01 hoặc 2011-09 nếu không ghi khác):
- Chỉ số ngoài Mỹ: `DEUIDXEUR` (DAX, nến từ 2013-09; tick từ 2012), `GBRIDXGBP` (FTSE 100), `EUSIDXEUR` (Euro Stoxx 50), `JPNIDXJPY` (Nikkei 225),
  `HKGIDXHKD` (Hang Seng).
- Tiền tệ: `USDJPY`, `AUDUSD`, `EURUSD`, `DOLLARIDXUSD` (DXY, từ 2017-12).
- Hàng hoá: `XAUUSD`, `LIGHTCMDUSD` (WTI).
- Lãi suất: `USTBONDTRUSD` (từ 2018-01), `TLTUSUSD` (từ 2017-01).
- Mỹ khác: `USSC2000IDXUSD` (Russell 2000, từ 2019-03), `IWMUSUSD` (ETF Russell 2000, từ 2017-01), `SPYUSUSD`,
  `QQQUSUSD` (CFD ETF, chỉ giờ Mỹ, từ 2017-01).
- Thành phần DXY để dựng DXY trước 2017-12: `GBPUSD`, `USDCAD`, `USDSEK`, `USDCHF` (cùng `EURUSD`, `USDJPY`).
- Khẩu vị rủi ro: `BTCUSD` (từ 2017-05, có giá cuối tuần).

Không lấy: `VOLIDXUSD` (VIX, chỉ từ 2023; dùng VIX ngày của Cboe), các mã cũ `US30USD`/`US500USD`/`USTECUSD` (dừng 2014).

Giới hạn của dữ liệu CFD, cần ghi rõ trong bài:
- Giá là báo giá của Dukascopy, không phải giá khớp trên sàn; khối lượng là khối lượng gắn với quote.
- Spread lấy từ chính dữ liệu bid/ask; kết quả gắn với giá của một nhà cung cấp.
- Nơi giao dịch thật (broker nào, phí, swap) còn mở (mục 7): nếu khác Dukascopy thì phải đo chênh lệch giá và chi phí.

**Dữ liệu dựng lại** (`data/derived/`):
- `m1_ticks/`: nến phút bid/ask dựng từ tick (`scripts/build_m1_from_ticks.py`), cho các mã giao dịch và cho DAX
  2011-09 → 2013-08 (bucket không có nến). Đối chiếu DAX 2013-10: OHLC và volume trùng 100% với nến của bucket ở
  15.656 phút; khác duy nhất là phút không có tick thì không có nến (không có nến lấp).
- `dxy_m1/`: DXY tổng hợp theo công thức ICE từ sáu cặp tiền (`scripts/build_dxy.py`), dùng trước khi `DOLLARIDXUSD`
  bắt đầu (2017-12). Đối chiếu với `DOLLARIDXUSD`: từ giữa 2018 mức giá khớp (tỷ lệ ≈ 1,000) và tương quan lợi nhuận
  5 phút ≥ 0,95 (trung vị 0,987); chỉ 2017-12 → 2018-04 lệch (giá 0,8–1,1%, tương quan 0,43–0,94), do CFD của
  Dukascopy lúc mới mở. Dùng DXY tổng hợp cho cả giai đoạn để chuỗi nhất quán.

**Số liệu ngày** (`scripts/fetch_daily.py`, `data/daily/`; mỗi dòng có `available_ms` thận trọng, cắt trước holdout):
- Lợi suất trái phiếu Mỹ 3 tháng, 2 năm, 10 năm (Bộ Tài chính, nguồn gốc của chuỗi DGS của FRED; FRED không vào được
  từ máy này), 2008–2024; dùng được từ 08:00 NY ngày hôm sau.
- VIX (2008–2024), VXN (từ 2009-09) của Cboe; dùng được từ 16:30 NY cùng ngày.
- Put/call tổng và cổ phiếu của Cboe: chỉ đến 2019-10-04 (sau đó Cboe không có file), nên không phủ OOS 2020–2024.
- COT legacy futures-only của CFTC cho ES, NQ, YM, vàng, EUR, JPY, DXY, 10-year note, WTI (2008–2024): vị thế thứ Ba,
  dùng được từ thứ Sáu 16:00 NY (dời nếu nghỉ lễ; các báo cáo trễ vì đóng cửa chính phủ 2013 và 2018–2019 chỉ dùng
  được sau khi CFTC công bố bù xong).
- AAII: không lấy được (aaii.com đòi đăng nhập).
- Không có nguồn miễn phí: VIX intraday trước 2023 (thay bằng biến động thực tự tính từ tick), volume intraday của
  futures (thay bằng số tick mỗi phút), trái phiếu Mỹ intraday trước 2016–2018.

**Kiểm tra dữ liệu** (`scripts/check_data.py`, thống kê theo mã và ngày NY; 2026-12-20):
- Không có quote ngược (ask < bid) ở mã nào, năm nào.
- Chỉ số 2012: bid = ask ở mọi tick (chỉ có giá giữa, không có spread). Chỉ số 2013–2014: dữ liệu giờ cash bắt đầu
  09:50 NY, 80–110 ngày mỗi năm hở > 15 phút trong giờ lõi. DAX 2012–2013: giá từ khoảng 09:00 Frankfurt. Vì vậy miền
  phát triển bắt đầu 2015 (mục 2).
- 2015–2024, ngày không bị `skip_day` loại: hở > 15 phút trong giờ lõi 3–12 ngày mỗi mã. Lặp lại trên mọi mã:
  2016-09-02 (mất feed 115 phút đúng sáng NFP), 2015-05-06, 2023-09-25; chỉ số Mỹ 2015-11-02 → 05 (mất giờ đầu sau
  khi Mỹ đổi giờ), 2016-06-30, 2020-03-09 và 2020-03-16 (circuit breaker 15 phút, là thật).
- Tick nhiễu: giá nhảy hơn 25 σ bền và hơn 3 spread trung vị rồi quay lại trong 5 tick (thường là ask hoặc bid
  chập chờn giữa hai mức, ví dụ Nasdaq 2017-02-10 ask nhảy 5 điểm khi spread 0,3). Ngày có > 100 tick như vậy: 25
  mã-ngày, phần lớn USDJPY.
- Ngày xấu (`research/calendar/bad_days.csv`, `scripts/build_bad_days.py`, `calendar.is_bad_day`): hở > 15 phút
  trong giờ lõi hoặc > 100 tick nhiễu. Trong miền phát triển: Dow 14, Nasdaq 12, S&P 12, USDJPY 18, EURUSD 5, vàng 4
  ngày. Backtest bỏ các ngày này. Ngưỡng đặt theo phân phối của thống kê, trước khi chấm lệnh nào. Circuit breaker
  2020-03 cũng bị bỏ theo quy tắc này (giữ quy tắc cơ học, không ngoại lệ).

**Lưu trữ:** `data/` (không đưa vào git): file gốc `data/raw/dukascopy/` giữ nguyên như tải về, Parquet theo mã và tháng ở
`data/dukascopy/` (tick) và `data/dukascopy_m1/` (nến). Manifest mỗi tháng (số file, số dòng, sha256 file gốc và Parquet)
ở `research/manifests/`, có trong git. Script từ chối tải tháng chạm holdout. Holdout sẽ tải sau, mù: chỉ in schema,
số null, số dòng.

**Lịch tin** (`scripts/build_events.py` → `research/calendar/events.csv`, trong git; 2008 → 2024, cắt trước holdout):
- Cột: `event`, `family`, `date` (ngày theo giờ nơi công bố), `time_ny`, `ts_ms` (UTC), `scheduled`, `time_source`
  (agency, fed_page, rule, window), `window_min`. Chỉ có lịch, không có giá trị số liệu. 4.591 tin.
- Ngày công bố lấy từ FRED `fred/release/dates` (cần `FRED_API_KEY`). Giờ theo lịch chuẩn của cơ quan: 08:30 NY cho
  NFP, CPI, PPI, bán lẻ, GDP, PCE, trợ cấp thất nghiệp, housing starts; 09:15 cho sản lượng công nghiệp; 10:00 cho
  JOLTS, doanh số nhà mới. Release housing của FRED gộp cả ngày doanh số nhà mới, nên housing starts bỏ các ngày đó.
- FOMC statement: release FOMC của FRED có ngày nào cũng có, nên lấy từ federalreserve.gov (trang từng năm và trang lịch). Giờ
  đọc từ dòng "For release at" của mỗi thông cáo; trang chỉ ghi "for immediate release" (khoảng trước 2013) dùng
  14:15, hoặc 12:30 cho kỳ có họp báo 2011-04 → 2012-12; từ 2013 là 14:00. 140 statement, 10 bất thường
  (`scheduled` = false, ví dụ 2008-10-08 07:00, 2020-03-03 10:00, 2020-03-15 17:00 Chủ nhật).
- Kiểm tra giờ (`scripts/check_events.py`, USDJPY 2011–2024): tỷ lệ |giá 5 phút sau tin| / trung vị |5 phút| trong
  giờ trước tin. Trung vị: NFP 16, FOMC 10, CPI 6,6, bán lẻ 6,2, GDP 4,2, trợ cấp thất nghiệp 3,0, housing 2,7,
  doanh số nhà mới 2,1, JOLTS 1,8, sản lượng công nghiệp 1,3 (gần như không phản ứng). Các FOMC phản ứng yếu đúng giờ
  đều có bước nhảy lớn ở +15/+30 phút (họp báo), không phải sai giờ. Trước 2011 không có tick để kiểm.
- Họp báo FOMC (`fomc_presser`, 81 lần): 14:15 NY năm 2011–2012, 14:30 từ 2013; mỗi quý đến 2018, mọi kỳ từ 2019.
- ECB (`ecb`, 164 kỳ; `ecb_presser` 45 phút sau): 13:45 giờ Frankfurt đến 2022-06-09, 14:15 từ 2022-07-21. Mốc đổi
  giờ đọc từ bước nhảy EURUSD: trước đó nhảy ở 13:45, sau đó ở 14:15.
- BoJ (`boj`, 156 kỳ, từ 2010): không có giờ cố định, công bố khi họp xong (đỉnh biến động USDJPY rải từ 10:00 đến
  15:00 Tokyo, phần lớn 11:30–13:00). `ts_ms` = 11:00 Tokyo, `window_min` = 180: quy tắc giao dịch phải tự phát hiện
  lúc ra tin trong khung đó (ví dụ cú sốc đầu tiên), không được dùng giờ đỉnh biết sau.
- Tồn kho dầu EIA (`eia_crude`, 887 tuần): thứ Tư 10:30 NY; có ngày lễ liên bang từ thứ Hai đến thứ Tư thì thứ Năm
  11:00; Giáng sinh hoặc năm mới rơi vào thứ Tư thì thứ Sáu 11:00 (127 tuần dời, quy tắc đọc từ WTI).
- Kiểm tra thêm: ECB 3,4 (EURUSD), họp báo ECB 2,5, họp báo FOMC 2,4, EIA 4,0 tuần thường và 2,8 tuần dời (WTI).
  Họp báo phản ứng nhỏ hơn statement vì phần lớn giá đã đi ở statement. EIA có vài tuần chậm vì sự cố hệ thống
  (2022–2023) không nằm trong quy tắc.
- Chưa có: ISM, UMich (FRED không có lịch), BoJ trước 2010.
- Nhân quả: lịch định sẵn được biết trước, nên dùng làm sự kiện; không dùng giá trị số liệu hay mức bất ngờ so với dự
  báo (không có nguồn đồng thuận lịch sử miễn phí). Mức bất ngờ được thay bằng phản ứng giá trong vài phút đầu.

**Dữ liệu ngày (nếu cần):** FRED, Cboe VIX và put/call, CFTC COT, AAII; mỗi giá trị có `available_ms` nhân quả.

## 2. Phân miền thời gian

| Miền | Khoảng | Vai trò |
|---|---|---|
| Phát triển | 2015-01-01 → 2024-12-31 (10 năm, mọi mã) | Thăm dò; chia tune và OOS walk-forward tuỳ nghiên cứu, không khoá trước |
| Holdout 1 | 2025-01-01 → 2026-12-31 | Mở một lần, cho kiểm định xác nhận |
| Holdout 2 | dòng quyết định từ 2027-01-01 | Dữ liệu tương lai, mù thật; chạy theo thủ tục đã đóng băng |

Ngày tính theo UTC, embargo 1 ngày: dòng quyết định cuối của miền phát triển là 2024-12-31 00:00 UTC. Seal đóng ngày
2026-12-18 (`research/holdout_seal.json`, đọc qua `goldenforest.seal`). Tháng 2026-12 tải sau khi hết tháng, cũng tải mù.
Trường `study` của seal ghi "US index futures": cùng ngày, sau khi niêm phong và trước khi tải dữ liệu nào, nghiên cứu
chuyển sang CFD vì giá dữ liệu futures; ngày 2026-12-19 nguồn chuyển từ Darwinex sang Dukascopy và miền phát triển kéo
về trước (từ 2018-07 thành 2012-01). Ngày 2026-12-20 điểm đầu chốt là 2015-01-01 cho mọi mã, theo kiểm tra dữ liệu
(mục 1): tick chỉ số năm 2012 không có spread (bid = ask), 2013–2014 mất đầu phiên cash (dữ liệu từ 09:50 NY);
vàng và FX sạch từ 2012 nhưng dùng cùng điểm đầu để các mã đồng nhất (cần cho họ D). Ngày holdout không đổi.
Dữ liệu 2011–2014 vẫn giữ, chỉ dùng làm warm-up cho feature có cửa sổ dài (như trung vị 20 lần cùng khung giờ).

## 3. Câu hỏi nghiên cứu (mở)

Câu hỏi chung: sau một sự kiện biết được tại thời điểm quyết định (tin định sẵn, cú sốc giá, mở phiên), có quy tắc vào
lệnh nào trên CFD chỉ số, vàng hoặc FX dự báo được lợi nhuận ròng ngoài mẫu, sau khi tính đủ spread, phí, độ trễ, trượt
giá và swap hay không? Mã giao dịch chưa chốt; chọn mã là một phần của thăm dò.

**Mã ứng viên:** Dow (`USA30IDXUSD`), DAX (`DEUIDXEUR`), S&P 500, Nasdaq-100, `USDJPY`, `EURUSD`, `XAUUSD`. Dầu
(`LIGHTCMDUSD`) để sau: spread khoảng 10 bp, đuôi rất dày (σ gấp 2,4 lần σ bền sau cú sốc).

**Họ sự kiện** (mọi định nghĩa chỉ đọc dữ liệu trước thời điểm quyết định):

| Họ | Định nghĩa | Nguồn |
|---|---|---|
| A. Tin định sẵn | 08:30 NY (NFP, CPI, PPI, bán lẻ, trợ cấp thất nghiệp), 10:00 (ISM, JOLTS, UMich), 14:00/14:30 (FOMC), 10:30 thứ Tư (EIA), ECB, BoJ | Lịch phát hành có lịch sử: ALFRED/FRED, lịch FOMC của Fed |
| B. Cú sốc giá | \|r5\| ≥ K × trung vị \|r5\| của cùng khung 5 phút NY trong 20 lần trước, và ≥ 5 × chi phí khứ hồi; cách nhau ≥ 60 phút | Giá |
| C. Mở phiên | Cash Mỹ 09:30, London 03:00, Tokyo 09:00 JST | Lịch |
| D. Lan truyền | Cú sốc ở mã X (gồm các mã feature), giao dịch mã Y | Giá |
| E. Mật độ tick | Số tick trong phút tăng vọt so với thường lệ (giống canopy) | Tick |

Đo mô tả trên miền phát triển 2015–2024 (K = 6, chưa xét hướng, không phải trial): 260–770 sự kiện B mỗi năm mỗi
mã, nhiều nhất lúc 08:35 và 14:05 NY. Sau cú sốc σ 60 phút tăng 1,2–1,6 lần mà spread gần như giữ nguyên; chi phí
khứ hồi / σ 60 phút: Dow 4,5%, DAX 4,6%, USDJPY 4,9%, EURUSD 5,0%, S&P 500 5,2%, Nasdaq 6,1%, vàng 8,6% (cùng giờ không
có sự kiện: 5,2–9,8%). Vào trễ 15 phút vẫn giữ gần đủ σ.

**Cửa sổ giao dịch:**
- Quyết định tại T + d, T là lúc nến sự kiện đóng, d ∈ {0, 1, 5, 15} phút; thăm dò mặc định d = 5.
- Horizon 15, 60 hoặc 240 phút, mặc định 60; đóng trước 16:00 NY. Thoát kiểu triple-barrier như canopy:
  R = k·σ·√H với σ đo trước sự kiện; chỉ gắn nhãn khi R ≥ 5 × chi phí khứ hồi.
- Không giữ lệnh qua 16:00–18:00 NY (rollover: spread FX phình 4–5 lần) và qua cuối tuần.

**Ngày bỏ qua** (`goldenforest.calendar.skip_day`, lịch XNYS của `exchange_calendars`): cuối tuần; ngày NYSE đóng
cửa; ngày NYSE đóng sớm; 22/12 → 2/1. FX và vàng bỏ thêm ngày nghỉ của thị trường trái phiếu Mỹ (lễ liên bang, gồm
Columbus và Veterans Day, và Good Friday). Đo trên miền phát triển, 09:30–13:00 NY: σ còn ×0,3 ngày NYSE đóng cửa (CFD
vẫn có giá, chi phí/σ ×2,7–3,3), ×0,6–0,7 ngày đóng sớm và cuối năm; USDJPY ×0,67 ngày Columbus/Veterans. Quy tắc
dựa trên σ và spread, không dựa trên lời lỗ, chốt trước khi thăm dò. Ngày lễ ngoài Mỹ (bank holiday Anh, Golden Week)
chưa xét.

Horizon, định nghĩa sự kiện, nhãn và luật giao dịch được chọn bằng nghiên cứu trên miền phát triển; mỗi tổ hợp
họ × mã × cửa sổ chấm trên OOS là một dòng trong `trials.jsonl`.

## 4. Mô phỏng khớp lệnh: yêu cầu tối thiểu

Engine: `src/goldenforest/fill.py` (một lệnh trên lưới tick; bản numpy `simulate` và bản vòng lặp
`simulate_reference` làm đặc tả, test so khớp trên 600 đường giá ngẫu nhiên), đọc tick qua `goldenforest.ticks.load`
(từ chối khoảng chạm holdout). Quy tắc đã cài:
- Lệnh có hiệu lực sau 1 giây; market vào ở tick đầu tiên sau đó (mua ask, bán bid).
- Limit vào khi phía đối diện xuyên qua ít nhất 1 tick, khớp đúng giá limit; hết hạn ở `entry_deadline_ms`.
- TP là limit (cũng phải xuyên 1 tick); SL là stop market, khớp ở giá xấu nhất trong 1 giây kể từ tick kích hoạt;
  cùng tick thì SL thắng; tick vào lệnh không được thoát.
- Thoát theo thời gian ở tick đầu tiên từ `exit_ms`; `flat_by` cắt horizon ở 15:59 NY; `rollovers` đếm số lần qua
  17:00 NY để tính swap. Phí tính mỗi chiều theo tỷ lệ notional.
- `tick` (bước giá cho quy tắc xuyên 1 tick; chốt 2026-12-20): mặc định là bước giá của dữ liệu Dukascopy (chỉ số
  và vàng 0,001; EURUSD 0,00001; USDJPY 0,001). Kiểm độ nhạy với các mức thận trọng hơn: chỉ số 0,1 / 0,5 / 1 điểm,
  vàng 0,01 / 0,05 / 0,1, FX 0,1 / 0,5 / 1 pip. Không dùng bước giá bằng spread (quá bi quan). Khi chốt nơi giao dịch
  (mục 7) thêm bước giá thật của nơi đó vào kiểm độ nhạy. Kiểm độ nhạy không phải trial mới: các mức chấm cùng
  trong một dòng trial.

Yêu cầu ban đầu:
- Giá trên lưới tick; lệnh có hiệu lực sau một độ trễ (đề xuất 1 giây).
- Lệnh limit mua chỉ khớp khi giá ask xuyên qua giá limit ít nhất 1 tick (bán: bid); không biết vị trí trong hàng đợi.
- Lệnh market và cắt lỗ khớp ở phía đối diện (mua ở ask, bán ở bid), theo quy tắc bi quan.
- Khi TP và SL cùng chạm trong một khoảng không phân biệt được thứ tự thì SL thắng.
- Spread theo bid/ask của dữ liệu; phí và swap của nơi giao dịch (mục 7) tính cho mỗi chiều và mỗi đêm giữ vị thế.
- Phí mặc định: biểu phí Dukascopy (2026-12-19, dukascopy.com/swiss/english/about/fee-schedule), USD trên 1 triệu USD
  mỗi chiều, mức thấp nhất trong ba tiêu chí nạp ròng, vốn, khối lượng 30 ngày. Chấm theo mức ≥$25k; kiểm độ nhạy ở <$5k.

  | Nạp ròng / vốn | FX | Chỉ số, kim loại, hàng hoá, bond |
  |---|---|---|
  | < $5k | 35 | 52,5 |
  | ≥ $25k | 25 | 37,5 |
  | ≥ $50k | 18 | 27 |

  MT4 thêm $5 mỗi triệu cho cả vòng. Đo trên miền phát triển (spread trung vị + 2 lần phí, so với |lợi nhuận 60 phút|
  trung vị theo giờ NY): Nasdaq và Dow 7–10% lúc 09–11 NY, S&P 500 10–14%, EURUSD/USDJPY 10–13% lúc 08–10 NY, vàng 16–18%
  lúc 08–11 NY (2020–2024), phiên Á và rollover 17:00 NY từ 30% đến trên 100%.

## 5. Quy ước đánh giá

- Mỗi lần chỉ đổi một yếu tố.
- Tầng tín hiệu: IC, lift ở q95 và mean R; tầng vị thế: lợi nhuận theo ngày, max DD, số vị thế.
- Báo khoảng dao động giữa các seed; tách Long và Short.
- Số seed: thăm dò dùng 3 seed; so sánh để chốt quyết định và hệ cuối dùng 5–6 seed, báo dải [min..max] trên các tổ
  hợp 3 seed. Sớm chạy một thí nghiệm khoảng 10 seed trên một mô hình đơn giản để đo trực tiếp dải nhiễu của 3 và
  5 seed trên dữ liệu này (canopy: 1 seed lệch Sharpe tới 1,2; ens 3 seed lệch q95 khoảng ±7% với Long, ±16%
  với Short, IR ngày khoảng ±25%; Short nhiễu hơn Long).
- Nhiễu seed khác nhau theo chỉ số: IC ổn định, lift q95 vừa, Sharpe/IR ngày rất nhiễu. So sánh biến thể dựa trên IC
  và lift q95, không dựa trên IR ngày.
- Kelly hay sizing đòn bẩy chỉ xét ở bước cuối.
- Mỗi báo cáo ghi riêng (A) mô hình được train trên gì và (B) luật giao dịch dùng để chấm.

### 5.1 Sự kiện đồng thời và suy diễn

- **Cụm** (chốt 2026-12-20): quy tắc chính là các sự kiện của mọi mã có thời điểm quyết định cách nhau ≤ 5 phút,
  hoặc cùng một tin ở mục 1 (ví dụ statement và họp báo FOMC), là một cụm. Một tin 08:30 kích hoạt nhiều mã cùng lúc
  nên kết quả của chúng không độc lập. Kiểm độ nhạy, báo kèm: cụm 60 phút (bằng horizon mặc định, bắt các lệnh chồng
  nhau) và cụm theo ngày giao dịch. Quy tắc chính đã chốt trước, không đổi theo kết quả.
- **Khoảng tin cậy** (chốt 2026-12-20): lời lỗ gộp theo ngày giao dịch, stationary bootstrap (Politis-Romano) với
  khối trung bình 5 ngày làm chính; kiểm độ nhạy, báo kèm: khối 1 ngày (bootstrap thường) và khối 20 ngày. Khoảng
  thay đổi nhiều theo độ dài khối nghĩa là kết quả dựa vào vài đợt chế độ thị trường.
- **Chọn hướng:** không có kiểm định riêng; đo bằng baseline B0 (mục 5.3), là cùng một phép tính. Không dùng sai số
  coi từng lệnh là độc lập.
- **Danh mục** (cập nhật 2026-12-22): vẫn báo kèm số liệu từng mã / từng nhánh (mỗi mã trong một nhánh tối đa 1 vị thế, mỗi lệnh rủi ro 1R). Tuy nhiên cổng mở holdout (mục 5.3) cho phép **bất kỳ danh mục nào** (đơn mã, đa mã, hoặc ghép đa chiến lược/nhánh với trọng số cố định hoặc nhân quả); mỗi cách ghép được ghi là một trial trong `trials.jsonl`. Số liệu theo lệnh báo kèm số cụm.

### 5.2 Walk-forward (chốt 2026-12-20)

Cách train không chốt trước: cửa sổ (mở rộng, trượt, trọng số theo tuổi), tần suất train lại, cách tune đều là một
phần cấu hình của trial và được thăm dò như canopy; miền train của hệ cuối chỉ chốt ở bước 6. Chỉ cố định các luật
chống rò rỉ và nơi đo:
- OOS là 2020–2024, đo theo từng năm dương lịch; dự báo cho năm Y chỉ dùng mô hình train trên dữ liệu trước năm Y
  (train lại tối đa mỗi năm một lần trừ khi cấu hình ghi khác, và vẫn chỉ dùng dữ liệu trước thời điểm dự báo).
  Năm năm OOS là đủ: có COVID 2020, năm giảm 2022 và hồi phục 2023–2024; sâu hơn ít ý nghĩa vì alpha suy giảm.
- Purge: bỏ khỏi train các sự kiện có horizon nhãn chạm điểm đầu đoạn OOS. Không embargo thêm: mọi lệnh nằm trong một
  ngày giao dịch NY (không giữ qua rollover 16:00–18:00 NY hay cuối tuần, `fill.flat_by`), và ranh giới năm nằm
  trong khoảng 22/12–2/1 vốn bị bỏ qua. (Embargo 1 ngày của seal holdout là chuyện khác, giữ nguyên.)
- Tune siêu tham số chỉ trong dữ liệu train; OOS không dùng để chọn gì trong fold đó.
- Kết quả trial là gộp các năm OOS, báo thêm từng năm.
- Hệ cuối cho holdout train theo cấu hình đã chọn, trên dữ liệu đến hết 2024, rồi đóng băng suốt holdout (2 năm
  không train lại), nên cấu hình nào cũng nên được nhìn thêm ở chỗ nó sống được 1–2 năm không train lại.

### 5.3 Baseline và cổng

Trial qua cổng (Sharpe OOS > 2) được chấm thêm các quy tắc ngây thơ trên cùng sự kiện, cùng cửa sổ và cùng chi phí;
trial không qua cổng không chạy baseline (chốt 2026-12-20):
- **B0 ngẫu nhiên:** trên đúng các lệnh của hệ, đảo hướng ngẫu nhiên theo cụm (quy tắc cụm mục 5.1) khoảng 10.000
  lần; báo phân vị của hệ trong phân phối đó (chỉ để tham khảo, không làm cổng). Đây cũng là kiểm định khả năng chọn
  hướng.
- **B1 theo đà:** luôn vào theo hướng của cú sốc. Với họ không có hướng sẵn (A tin định sẵn, C mở phiên): hướng của
  biến động từ T đến T + d.
- **B2 đảo chiều:** ngược với B1.
- **B3 không sự kiện:** cùng quy tắc, cùng giờ NY, vào những ngày không có sự kiện (tách phần nhờ sự kiện với phần nhờ
  giờ trong ngày).
- **B4 một chiều:** luôn Long, và luôn Short, trên cùng các sự kiện: tách phần lợi nhuận nhờ xu hướng chung (chỉ số
  và vàng tăng mạnh 2020–2024) với phần nhờ chọn hướng.

**Cổng chính (cập nhật 2026-12-22):** chỉ hệ hoặc **danh mục bất kỳ** có Sharpe OOS > 2 mới được chạy holdout. Cách tính:
- Lợi nhuận ròng theo ngày của hệ hoặc danh mục (đơn mã, đa mã, hoặc đa chiến lược/nhánh ghép bằng trọng số cố định hoặc nhân quả; đã trừ spread, phí, swap); ngày không có lệnh tính 0 và vẫn được đếm.
- Năm hoá √252; gộp cả 5 fold OOS 2020–2024 thành một chuỗi. Sharpe từng năm và từng mã/nhánh báo kèm, không yêu cầu từng năm hay từng mã > 2.
- Ở mức chi phí mặc định (bước giá của dữ liệu, phí Dukascopy mức ≥ $25k); các mức thận trọng hơn chỉ báo kèm.
- Không yêu cầu hơn baseline nào; baseline B0–B4 báo kèm.
- Hệ/danh mục có Sharpe OOS cao nhất trong nhiều trial bị thổi phồng do chọn; holdout là nơi đo lại.

### 5.4 Thế nào là một trial

- **Một trial** = một cấu hình đầy đủ được chấm trên OOS (5 fold) một lần: họ sự kiện và tham số, tập mã, cửa sổ
  (d, H, k), định nghĩa nhãn, tập feature, lớp mô hình cùng không gian tìm siêu tham số, luật giao dịch. Tune trong train
  không tính thêm trial, nhưng ghi kích thước không gian tìm. Sửa bất kỳ phần nào rồi chấm lại là trial mới, kể cả
  sửa lỗi (ghi `fixes: <trial id>`).
- **Không phải trial:** thống kê mô tả không có hướng lệnh và không chấm lời lỗ (như các số đo chi phí/σ ở mục 3, 4).
- **Baseline B0–B4 không phải trial:** là quy tắc cố định, không có gì để chọn, nên không thêm lần thử; chúng là mốc
  (gate) để so. Chỉ chấm cho trial qua cổng, cùng sự kiện, cùng cửa sổ, cùng chi phí, và ghi trong trường `baselines` của
  chính dòng trial đó (trial khác để trống). Không chạy baseline riêng trên OOS để dò xem họ, mã hay cửa sổ nào đáng nghiên cứu: làm vậy là chọn theo
  lời lỗ OOS, khi đó mỗi lần dò phải ghi là một trial.
- **Ghi `research/trials.jsonl`** (chỉ ghi thêm): id, thời điểm, commit code, hash cấu hình, hash manifest dữ liệu,
  seed, môi trường, họ, chỉ số theo fold (IC, lift q95, mean R, lợi nhuận ngày), và baseline B0–B4 nếu qua cổng.
- **Đa kiểm định:** chỉ để báo cáo, không làm cổng (cổng là holdout, mục 0). N của DSR là tổng số trial trong sổ;
  báo thêm N hiệu dụng (phân cụm theo tương quan lợi nhuận ngày giữa các trial) và PBO trên các trial cùng họ. Không
  giới hạn số trial; không xoá dòng nào.

## 6. Thứ tự công việc

1. ~~Seal tối giản (holdout 1, holdout 2, giữ mù dữ liệu), đóng dấu thời gian, push.~~ Xong 2026-12-18.
2. ~~`scripts/fetch_dukascopy.py`, `scripts/fetch_dukascopy_m1.py`: tải miền phát triển.~~ Xong 2026-12-19. Holdout tải mù sau.
3. ~~Kiểm tra dữ liệu, ngày xấu, lịch tin (mục 1).~~ Xong 2026-12-20.
4. ~~Engine khớp lệnh, simulator tham chiếu, test; backtest, sổ trial, suy diễn.~~ Xong 2026-12-20.
5. Thăm dò trên miền phát triển, ghi `trials.jsonl`.
6. Chọn hệ, đóng băng, đăng ký, mở holdout 1.
7. Holdout 2: paper trade hoặc chấm cơ học khi đủ dữ liệu.

## 7. Việc chờ quyết

- Nơi giao dịch thật và chi phí của nó (spread, phí, swap). Ứng viên: Dukascopy, Darwinex Zero (đã mua gói futures MT5;
  quote ES/NQ/YM của gói chỉ đủ dày từ 2021–2025, dùng được để đo chi phí, không dùng để thăm dò).
- Ghi sentiment realtime (IG, OANDA), vì nguồn này không có lịch sử. (Tick và swap MT5: đã duyệt 2026-12-23, `scripts/record_mt5.py`; tick MT5
  thực ra có lịch sử trên máy chủ, chỉ swap là không.)
- Duyệt các nháp: lịch tin (mục 1), 5.1–5.4.
