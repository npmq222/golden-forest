# Mô hình gộp nhiều loại sự kiện (Dev 2011-09 → 2019, giá giữa, chưa phí)

Script [`explore_pooled_events_2011_2019.py`](../../scripts/explore_pooled_events_2011_2019.py); thiết kế và luật dừng commit ở `73dbc6e`, trước khi chạy.
Công cụ dùng chung: `goldenforest.validate`. Không đọc giá 2020+, không ghi trial. Sổ Dev: `research/dev_ledger.jsonl`.

## Kết luận

1. **Đóng ML đoán hướng quanh sự kiện.** Không mô hình nào dự báo được loại sự kiện chưa từng thấy tốt hơn lịch giả (p nhỏ nhất 0,23 với quy luật chung, 0,26 với ML).
2. **Không có quy luật "trước sự kiện thì giá trôi" chung cho các loại sự kiện.** Phép thử đủ nhạy: nếu mọi loại sự kiện cùng có drift 0,05 sigma, nó bắt được 100% số lần ở cửa sổ
   1 ngày và 63% ở cửa sổ 5 ngày.
3. **Tuần đáo hạn không được mô hình gộp ủng hộ.** Chỉ số cổ phiếu `+0,21` sigma (t = 1,8), nhưng các hiệu ứng 5 ngày không khác nhau hơn mức may rủi, nên sau khi co chỉ còn khoảng 0.

## Cách làm

- 17 loại sự kiện × 4 nhóm tài sản (9 chỉ số, 7 cặp tiền so với USD, vàng/bạc, dầu/đồng). Mới so với lần trước: ISM ×2, JOLTS, nhà ở ×2, sản lượng công nghiệp, đấu giá 10 và
  30 năm, tuần đáo hạn.
- Hai cửa sổ: từ 15:55 hôm trước (`PRE1`) hoặc 5 ngày trước (`PRE5`) đến 5 phút trước tin.
- Mỗi lần giấu hẳn một loại sự kiện, học từ các loại còn lại, rồi dự báo loại bị giấu.
- Mốc so: 400 lịch giả, dời sự kiện 5 hoặc 10 ngày giao dịch trong từng tháng, giữ nguyên thứ trong tuần và các sự kiện trùng ngày.

## Kết quả

| | Thật | Lịch giả: trung bình | Lịch giả: mốc 95% | p | Cần |
|---|---|---|---|---|---|
| Quy luật chung, 1 ngày | +0,040 | -0,114 | +0,190 | 0,23 | < 0,025 |
| Quy luật chung, 5 ngày | -0,062 | +0,091 | +0,409 | 0,79 | < 0,025 |
| Ridge, 1 ngày | -0,003 | -0,008 | +0,028 | 0,41 | < 0,0125 |
| Ridge, 5 ngày | +0,019 | +0,001 | +0,048 | 0,26 | < 0,0125 |
| LightGBM, 1 ngày | -0,035 | -0,023 | +0,021 | 0,69 | < 0,0125 |
| LightGBM, 5 ngày | -0,054 | -0,026 | +0,015 | 0,86 | < 0,0125 |

Bỏ FOMC và ECB: 0,20 và 0,75, kết luận không đổi.

**Độ nhạy của phần ML** (tỉ lệ phát hiện khi cài tương quan giả theo mức VIX):

| Tương quan cài | Ridge 1 / 5 ngày | LightGBM 1 / 5 ngày |
|---|---|---|
| 0,05 | 8% / 3% | 5% / 2% |
| 0,10 | 92% / 37% | 77% / 45% |
| 0,15 | 100% / 95% | 100% / 98% |

Nên phần ML chỉ loại được tín hiệu cỡ 0,10 trở lên ở cửa sổ 1 ngày; tín hiệu cỡ 0,05 thì dữ liệu này không thấy được.

## Bảng co (dùng làm kỳ vọng ban đầu cho nhánh sự kiện mới)

Các ô `PRE1` mạnh nhất, đơn vị sigma ngày:

| Ô | Hiệu ứng (t) | 2011–15 / 2016–19 | Sau khi co |
|---|---|---|---|
| ECB, chỉ số | +0,27 (3,0) | +0,36 / +0,23 | +0,07 |
| Đấu giá 10 năm, ngoại tệ so với USD | +0,19 (2,5) | +0,23 / +0,18 | +0,04 |
| Bán lẻ, vàng/bạc | -0,17 (-2,4) | -0,28 / -0,06 | -0,09 |
| FOMC, ngoại tệ so với USD | +0,22 (2,3) | +0,19 / +0,23 | +0,03 |
| FOMC, vàng/bạc | +0,18 (1,4) | +0,16 / +0,22 | -0,01 |
| CPI, vàng/bạc | +0,06 (0,9) | +0,10 / +0,01 | 0,00 |

- Ô mạnh nhất trong 68 ô không vượt may rủi: p = 0,15 (`PRE1`), 0,13 (`PRE5`), tính sau khi đã xem kết quả.
- ECB là lời cảnh báo: dương ở cả hai nửa Dev, rồi thua trên 2020–2024 (`T00015`, `-0,82`). Hai nửa Dev cùng dấu là chưa đủ để dựng nhánh.
- Phép co coi mọi loại sự kiện như nhau. FOMC có lý do riêng và kết quả 2020–2024 riêng, nên bảng này không phải lý do để bỏ PF_CORE3 hay PRE_CPI.
- Đấu giá 10 năm: phần lớn đến từ USDJPY (`+0,24`; EURUSD `+0,08`, GBPUSD `+0,06`). Không đuổi theo.

## Đã kiểm

- Tính lại 6 hiệu ứng từ nến phút bằng code riêng: cùng dấu, cùng cỡ. Thống kê chính tính bằng vòng lặp thô cho cùng số (0,0404).
- ECB, chỉ số: thiếu 20/76 ngày, đều ở 2011–2013, khi CFD chỉ số chưa có giá qua đêm.
- Test: 105/105 qua, trong đó 6 test mới cho công cụ kiểm định.

## Giới hạn

- Ngày ISM suy từ quy tắc (ngày làm việc thứ nhất và thứ ba), chưa đối chiếu lịch gốc. Chưa có UMich, BoE.
- Chỉ xét drift trước tin, không xét sau tin.
- FOMC, ECB, CPI đã được xem ở các lần thử trước trên cùng giai đoạn.
