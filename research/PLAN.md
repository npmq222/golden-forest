# Kế hoạch nghiên cứu golden-forest

**Bản làm việc 0.2, 2026-12-19.** Đây là tài liệu sống: sửa thẳng khi nghiên cứu cho thấy cần đổi, không ghi "sai lệch".
Đây không phải bản đăng ký. Bản đăng ký là văn bản xác nhận viết ở bước 6 của mục 6.

## 0. Nguyên tắc

1. **Thăm dò tự do, xác nhận khoá muộn.** Chỉ khoá sớm hai thứ, trong seal (`research/holdout_seal.json`): miền ngày
   holdout và quy tắc giữ mù dữ liệu holdout. Seal không ghi nguồn dữ liệu hay phương pháp. Sự kiện, feature, horizon,
   mô hình, luật giao dịch và sizing đều được thăm dò tự do trên miền phát triển.
2. **Đếm mọi lần thử.** Mỗi biến thể được chấm trên OOS ghi một dòng vào `research/trials.jsonl` (chỉ ghi thêm). N,
   DSR và PBO lúc viết bài tính từ sổ này.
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

**Mã giao dịch: tick bid/ask** (`scripts/fetch_dukascopy.py`), CFD chỉ số của Dukascopy:

| Mã | Chỉ số | Có tick từ | Tick 2011–2024 |
|---|---|---|---|
| `USA500IDXUSD` | S&P 500 | 2011-09 | 154 triệu |
| `USATECHIDXUSD` | Nasdaq-100 | 2011-09 | 533 triệu |
| `USA30IDXUSD` | Dow Jones | 2011-09 | 373 triệu |

Mật độ tick tăng mạnh từ 2015 và đổi theo năm (S&P 500 thưa hơn hẳn hai mã kia); phải kiểm trước khi dùng mật độ tick
làm feature. Mỗi tick là một lần đổi giá tốt nhất (thời điểm mili giây UTC, bid, ask, khối lượng hai phía), không phải
trade.

**Mã feature: nến 1 phút bid/ask** (`scripts/fetch_dukascopy_m1.py`; có quote từ 2011-01 hoặc 2011-09 nếu không ghi khác):
- Chỉ số ngoài Mỹ: `DEUIDXEUR` (DAX, nến từ 2013-09; tick từ 2012), `GBRIDXGBP` (FTSE 100), `EUSIDXEUR` (Euro Stoxx 50), `JPNIDXJPY` (Nikkei 225),
  `HKGIDXHKD` (Hang Seng).
- Tiền tệ: `USDJPY`, `AUDUSD`, `EURUSD`, `DOLLARIDXUSD` (DXY, từ 2017-12).
- Hàng hoá: `XAUUSD`, `LIGHTCMDUSD` (WTI).
- Lãi suất: `USTBONDTRUSD` (từ 2018-01), `TLTUSUSD` (từ 2017-01).
- Mỹ khác: `USSC2000IDXUSD` (Russell 2000, từ 2019-03), `SPYUSUSD`, `QQQUSUSD` (CFD ETF, chỉ giờ Mỹ, từ 2017-01).
- Khẩu vị rủi ro: `BTCUSD` (từ 2017-05, có giá cuối tuần).

Không lấy: `VOLIDXUSD` (VIX, chỉ từ 2023; dùng VIX ngày của Cboe), các mã cũ `US30USD`/`US500USD`/`USTECUSD` (dừng 2014).

Giới hạn của dữ liệu CFD, cần ghi rõ trong bài:
- Giá là báo giá của Dukascopy, không phải giá khớp trên sàn; khối lượng là khối lượng gắn với quote.
- Spread lấy từ chính dữ liệu bid/ask; kết quả gắn với giá của một nhà cung cấp.
- Nơi giao dịch thật (broker nào, phí, swap) còn mở (mục 7): nếu khác Dukascopy thì phải đo chênh lệch giá và chi phí.

**Lưu trữ:** `data/` (không đưa vào git): file gốc `data/raw/dukascopy/` giữ nguyên như tải về, Parquet theo mã và tháng ở
`data/dukascopy/` (tick) và `data/dukascopy_m1/` (nến). Manifest mỗi tháng (số file, số dòng, sha256 file gốc và Parquet)
ở `research/manifests/`, có trong git. Script từ chối tải tháng chạm holdout. Holdout sẽ tải sau, mù: chỉ in schema,
số null, số dòng.

**Dữ liệu ngày (nếu cần):** FRED, Cboe VIX và put/call, CFTC COT, AAII; mỗi giá trị có `available_ms` nhân quả.

## 2. Phân miền thời gian

| Miền | Khoảng | Vai trò |
|---|---|---|
| Phát triển | 2012-01-01 → 2024-12-31 (13 năm; điểm đầu còn mở, dữ liệu trước 2015 thưa) | Thăm dò; chia tune và OOS walk-forward tuỳ nghiên cứu, không khoá trước |
| Holdout 1 | 2025-01-01 → 2026-12-31 | Mở một lần, cho kiểm định xác nhận |
| Holdout 2 | dòng quyết định từ 2027-01-01 | Dữ liệu tương lai, mù thật; chạy theo thủ tục đã đóng băng |

Ngày tính theo UTC, embargo 1 ngày: dòng quyết định cuối của miền phát triển là 2024-12-31 00:00 UTC. Seal đóng ngày
2026-12-18 (`research/holdout_seal.json`, đọc qua `goldenforest.seal`). Tháng 2026-12 tải sau khi hết tháng, cũng tải mù.
Trường `study` của seal ghi "US index futures": cùng ngày, sau khi niêm phong và trước khi tải dữ liệu nào, nghiên cứu
chuyển sang CFD vì giá dữ liệu futures; ngày 2026-12-19 nguồn chuyển từ Darwinex sang Dukascopy và miền phát triển kéo
về trước (từ 2018-07 thành 2012-01). Ngày holdout không đổi.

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

Chi tiết viết khi làm engine. Tối thiểu cần có:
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

## 6. Thứ tự công việc

1. ~~Seal tối giản (holdout 1, holdout 2, giữ mù dữ liệu), đóng dấu thời gian, push.~~ Xong 2026-12-18.
2. ~~`scripts/fetch_dukascopy.py`, `scripts/fetch_dukascopy_m1.py`: tải miền phát triển.~~ Xong 2026-12-19. Holdout tải mù sau.
3. Kiểm tra dữ liệu: khoảng trống, phiên, ngày lễ, nghỉ bảo trì.
4. Engine khớp lệnh, kèm simulator tham chiếu và test.
5. Thăm dò trên miền phát triển, ghi `trials.jsonl`.
6. Chọn hệ, đóng băng, đăng ký, mở holdout 1.
7. Holdout 2: paper trade hoặc chấm cơ học khi đủ dữ liệu.

## 7. Việc chờ quyết

- Nơi giao dịch thật và chi phí của nó (spread, phí, swap). Ứng viên: Dukascopy, Darwinex Zero (đã mua gói futures MT5;
  quote ES/NQ/YM của gói chỉ đủ dày từ 2021–2025, dùng được để đo chi phí, không dùng để thăm dò).
- Ghi liên tục tick MT5 và sentiment realtime (IG, OANDA) từ nay, vì các nguồn này không có lịch sử.
- Điểm đầu miền phát triển: 2012 hay 2015 (khi tick đủ dày).
