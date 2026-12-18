# Kế hoạch nghiên cứu golden-forest

**Bản làm việc 0.1, 2026-12-18.** Đây là tài liệu sống: sửa thẳng khi nghiên cứu cho thấy cần đổi, không ghi "sai lệch".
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

**Nguồn:** Databento `GLBX.MDP3` (CME Globex), schema `tbbo`: mỗi trade kèm BBO ngay trước nó. Các trường dùng:
`ts_event`, `ts_recv`, `price`, `size`, `side` (phía chủ động), `bid_px_00`, `ask_px_00`, `bid_sz_00`, `ask_sz_00`.
`tbbo` không thấy quote đổi giữa hai trade; mọi quy tắc khớp lệnh phải tính đến giới hạn này (mục 4).

| Mã | Chỉ số | Hệ số | Bước giá | Giá trị 1 tick |
|---|---|---|---|---|
| `ES` | S&P 500 | $50 | 0,25 | $12,50 |
| `NQ` | Nasdaq-100 | $20 | 0,25 | $5,00 |
| `YM` | Dow Jones | $5 | 1,00 | $5,00 |

Hợp đồng đáo hạn theo quý (H, M, U, Z). Globex giao dịch gần 23 giờ/ngày, nghỉ 17:00–18:00 New York. Lịch nghỉ và giờ
rút ngắn lấy từ chính dữ liệu, rồi đối chiếu với `goldenforest.calendar`.

**Lưu trữ:** Parquet theo mã và tháng, manifest sha256 cho mỗi file. Tháng thuộc holdout tải "mù": chỉ in schema, số
null, số dòng.

**Chi phí:** trước mỗi lần tải chạy `metadata.get_cost`, báo số tiền và chờ duyệt.

**Dữ liệu ngày (nếu cần):** FRED, Cboe VIX, CFTC COT, mỗi giá trị có `available_ms` nhân quả.

## 2. Phân miền thời gian

| Miền | Khoảng | Vai trò |
|---|---|---|
| Phát triển | từ đầu dữ liệu được tải tới 2024-12-31 | Thăm dò; chia tune và OOS walk-forward tuỳ nghiên cứu, không khoá trước |
| Holdout 1 | 2025-01-01 → 2026-12-31 | Mở một lần, cho kiểm định xác nhận |
| Holdout 2 | dòng quyết định từ 2027-01-01 | Dữ liệu tương lai, mù thật; chạy theo thủ tục đã đóng băng |

Ngày tính theo UTC, embargo 1 ngày: dòng quyết định cuối của miền phát triển là 2024-12-31 00:00 UTC. Seal đóng ngày
2026-12-18 (`research/holdout_seal.json`, đọc qua `goldenforest.seal`). Tháng 2026-12 tải sau khi hết tháng, cũng tải mù.

## 3. Câu hỏi nghiên cứu (mở)

Câu hỏi chung: trên futures chỉ số Mỹ, có quy tắc vào lệnh nào dự báo được lợi nhuận ròng ngoài mẫu, sau khi tính đủ
spread, bước giá, độ trễ, trượt giá và phí hay không?

Các hướng thăm dò ban đầu. Đây là giả thuyết, chưa phải cam kết:
- Sự kiện khối lượng hoặc biến động nội ngày, đã khử chu kỳ theo phút New York.
- Phản ứng quanh tin 08:30 NY và giờ mở phiên cash 09:30 NY.
- Quan hệ dẫn dắt giữa ES, NQ và YM.
- Vào lệnh limit hay market; giữ trong ngày hay qua đêm.

Horizon, định nghĩa sự kiện, nhãn và luật giao dịch sẽ được chọn bằng nghiên cứu trên miền phát triển.

## 4. Mô phỏng khớp lệnh: yêu cầu tối thiểu

Chi tiết viết khi làm engine. Tối thiểu cần có:
- Giá trên lưới tick; lệnh có hiệu lực sau một độ trễ (đề xuất 1 giây).
- Lệnh limit chỉ khớp khi có trade xuyên qua giá ít nhất 1 tick. `tbbo` không cho biết vị trí trong hàng đợi.
- Lệnh market và cắt lỗ khớp ở phía đối diện của BBO, theo quy tắc bi quan.
- Khi TP và SL cùng chạm trong một khoảng không phân biệt được thứ tự thì SL thắng.
- Phí tính theo hợp đồng (môi giới + sàn), là một tham số.
- Roll hợp đồng: vị thế không vắt qua ngày roll.

## 5. Quy ước đánh giá

- Mỗi lần chỉ đổi một yếu tố.
- Tầng tín hiệu: IC, lift ở q95 và mean R; tầng vị thế: lợi nhuận theo ngày, max DD, số vị thế.
- Báo khoảng dao động giữa các seed; tách Long và Short.
- Số seed: thăm dò dùng 3 seed; so sánh để chốt quyết định và hệ cuối dùng 5–6 seed, báo dải [min..max] trên các tổ
  hợp 3 seed. Sớm chạy một thí nghiệm khoảng 10 seed trên một mô hình đơn giản để đo trực tiếp dải nhiễu của 3 và
  5 seed trên dữ liệu futures (canopy: 1 seed lệch Sharpe tới 1,2; ens 3 seed lệch q95 khoảng ±7% với Long, ±16%
  với Short, IR ngày khoảng ±25%; Short nhiễu hơn Long).
- Nhiễu seed khác nhau theo chỉ số: IC ổn định, lift q95 vừa, Sharpe/IR ngày rất nhiễu. So sánh biến thể dựa trên IC
  và lift q95, không dựa trên IR ngày.
- Kelly hay sizing đòn bẩy chỉ xét ở bước cuối.
- Mỗi báo cáo ghi riêng (A) mô hình được train trên gì và (B) luật giao dịch dùng để chấm.

## 6. Thứ tự công việc

1. ~~Seal tối giản (holdout 1, holdout 2, giữ mù dữ liệu), đóng dấu thời gian, push.~~ Xong 2026-12-18.
2. `scripts/fetch_databento.py`: báo giá, chờ duyệt, tải miền phát triển; tải holdout mù.
3. Kiểm tra dữ liệu: roll, khoảng trống, phiên, ngày lễ.
4. Engine khớp lệnh, kèm simulator tham chiếu và test.
5. Thăm dò trên miền phát triển, ghi `trials.jsonl`.
6. Chọn hệ, đóng băng, đăng ký, mở holdout 1.
7. Holdout 2: paper trade hoặc chấm cơ học khi đủ dữ liệu.

## 7. Việc chờ quyết

- Tải từ năm nào (dữ liệu có từ 2010-06) và chi phí chấp nhận được.
- Quy tắc roll: chuỗi liên tục của Databento (`ES.v.0`, theo volume) hay tự tải từng hợp đồng rồi roll theo quy tắc riêng.
- Phí mỗi hợp đồng dùng làm mặc định.
