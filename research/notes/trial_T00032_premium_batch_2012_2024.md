# T00032: chín luật chưa từng thử (2012–2024, 2026-12-25): không nhận luật nào

**Kết luận: 0/9 luật qua cả hai giai đoạn.** Danh mục vẫn là 4 nhánh. Luật commit trước khi chạy (`69deda0`), mỗi ý tưởng đúng một cấu hình. Không đọc giá từ 2025.

Bước 1 (2012–2019) và bước 2 (2020–2024) đều cần `p` < 0,10 và lãi ròng dương; bước 2 cần thêm ít nhất 3/5 năm dương. May mắn cho khoảng 0,1 luật.

| Luật | Giữ | `p` 12–19 | Ròng 12–19, bp | `p` 20–24 | Ròng 20–24, bp | |
|---|---|---:|---:|---:|---:|---|
| Mua chỉ số Mỹ khi doanh nghiệp được mua lại cổ phiếu | 5 ngày | 0,054 | +19,6 | 0,778 | +2,9 | trượt bước 2 |
| Vàng về mốc 25 USD ngày quyền chọn COMEX đáo hạn | 4 giờ | 0,020 | +6,3 | 0,730 | -0,2 | trượt bước 2 |
| Vàng đi tiếp hướng phiên Âu | cuối phiên | 0,017 | +0,0 | 0,179 | -0,8 | trượt bước 2 |
| Chỉ số Mỹ, 24 giờ trước ISM | 1 ngày | 0,426 | +3,2 | 0,198 | +17,2 | trượt bước 1 |
| Chỉ số Mỹ, 24 giờ trước GDP | 1 ngày | 0,265 | +7,4 | 0,833 | -16,5 | trượt |
| Chỉ số Mỹ khi VIX thấp hơn VIX3M | 1 ngày | 0,689 | +2,1 | 0,901 | +3,4 | không hơn luôn mua |
| Chỉ số Mỹ qua đêm sau phiên giảm | 15 giờ | 0,912 | +1,2 | 0,730 | +0,8 | trượt |
| Dow, vàng, EUR trước biên bản FOMC | 1 ngày | 0,463 | -4,6 | 0,885 | -9,9 | trượt |
| Vàng, 24 giờ trước PCE | 1 ngày | 0,963 | -19,1 | 0,770 | +1,3 | trượt |

- Phần bù trước tin không lan từ FOMC và CPI sang biên bản FOMC, PCE hay GDP. Cùng với `T00031`, điều này làm yếu cách giải thích "phần bù rủi ro trước tin" cho PF_CORE3 và PRE_CPI.
- Lãi ròng dương của chỉ số Mỹ ở nhiều dòng chủ yếu là đà tăng chung: `p` so với cùng giờ ở tuần khác không nhỏ.
- Phí qua đêm ở đây là 0,6 bp mỗi đêm, thấp hơn thực tế khi mua chỉ số năm 2022–2024.

## Kiểm lại
- Ngày biên bản FOMC và ISM được tính bằng quy tắc: nến ngay sau giờ công bố có phương sai gấp 18–21 lần (biên bản) và 2,7–3,6 lần (ISM) ngày thường.
- Kiểm nhân quả đạt: cắt dữ liệu phía sau không đổi quyết định phía trước.
- Hai luật vàng đã được thấy trên 2012–2016 trong đợt săn, nên bước 1 của chúng không phải dữ liệu mới.
- Yếu: CFD chỉ số Mỹ 2012 không có spread, trước 2018 ít giá ngoài giờ.

Dữ liệu mới: `data/daily/vix3m.parquet` (Cboe, từ 2009-09). Script: [`explore_premium_batch_2012_2024.py`](../../scripts/explore_premium_batch_2012_2024.py).
