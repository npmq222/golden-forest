# Khảo sát nguồn dự báo trước tin (2026-12-24)

Chỉ đọc trang web công khai. Chưa tải bộ dữ liệu nào, chưa đăng ký, chưa tốn tiền, không ghi trial.

## Kết luận

1. **Không mua dữ liệu đồng thuận lúc này.** Có nguồn rẻ (29–200 USD), nhưng không nguồn nào nêu tên hãng khảo sát, và không nguồn nào bảo đảm mọi dự báo đều là số có trước tin.
2. **Đánh theo hướng tin SAU khi tin ra: không đáng thử thêm.** Bằng chứng ở dưới, gồm cả phép đo của chính dự án.
3. **Có một ý mới đáng thử, miễn phí:** biết trước tin CPI sẽ lệch về phía nào. Fed Cleveland công bố dự báo CPI mỗi ngày làm việc từ quý 3/2013; so với dự báo thị trường thì ra khoảng lệch, và khoảng lệch này có **trước** giờ tin.

## Nguồn

| Nguồn | Dự báo từ năm | Giá | Vấn đề |
|---|---|---|---|
| [Fed Cleveland, Inflation Nowcasting](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting) | quý 3/2013, từng ngày; CPI và CPI lõi, tháng và năm | miễn phí, có nút tải CSV | Là mô hình, không phải đồng thuận. [Bài đánh giá của chính Fed Cleveland](https://www.clevelandfed.org/publications/economic-commentary/2023/ec-202306-real-time-assessment-inflation-nowcasting-cleveland-fed) nói nó chính xác hơn Blue Chip và SPF; từ 2013:Q3 dùng số đã đăng theo thời gian thực |
| Lịch kinh tế trong MetaTrader 5 (máy đã cài) | người dùng báo có từ 2007, chưa kiểm | miễn phí | [Tài liệu](https://www.mql5.com/en/book/advanced/calendar/calendar_overview) nói số có thể bị sửa sau, không có giờ sửa; phải xuất bằng script MQL5; múi giờ theo máy chủ |
| [Finance Calendar](https://www.financecalendar.com/api/coverage/) | 2010 | 29 USD/tháng cho gói 20 năm | Dịch vụ mới mở 2026-08; tự ghi rằng số cũ có thể không kiểm được là có trước tin; không nêu nguồn |
| [Hindsight Data](https://hindsightapi.com/) | 2008 (CPI, CPI lõi theo tháng) | 199,95 USD một lần | Không bảo đảm số thật lúc công bố; không nêu nguồn |
| [FinanceFlowAPI](https://financeflowapi.com/pricing/) | không rõ | 50 USD/tháng | Điều khoản cấm tải hàng loạt |
| [Helious](https://helious.io/developers/economic-calendar-api/) | 10 năm gần nhất | 99 USD/tháng | Thiếu 2013–2016 |
| Forex Factory (bản sao trên Hugging Face, GitHub) | 2007 | miễn phí | **Không dùng:** kết quả tìm kiếm trích [trang thông báo của họ](https://www.forexfactory.com/notices) là cấm sao chép cơ sở dữ liệu lịch (trang chặn đọc tự động nên chưa đọc nguyên văn) |
| [Fed San Francisco, bất ngờ FOMC](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) | không nêu | miễn phí | Đo bằng phản ứng giá trong 30 phút quanh tin, nên chỉ biết **sau** tin |
| Trading Economics | | | Trang giá chặn đọc tự động, chưa xem được |

## Sau tin còn gì để đánh?

- **Dự án đã đo:** phản ứng 95 phút sau NFP, CPI, bán lẻ, PPI, GDP, PCE ở vàng có đi tiếp không: đến cuối phiên ic +0,043 (p 0,22), một ngày -0,004 (p 0,53). `news_shock_follow` (FX) trượt trên 2017–2019 (p 0,43).
  Hướng phản ứng đầu tiên đã chứa phần lớn dấu của bất ngờ, nên thêm số đồng thuận khó đổi kết luận này.
- [Kurov và cộng sự, ECB WP 1901](https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp1901.en.pdf): hợp đồng S&P và trái phiếu Mỹ phản ánh tin gần như ngay; chỉ 3 loại tin còn điều chỉnh sau phút đầu, và 5 phút được coi là đủ.
  Ở 7/21 loại tin, giá đi đúng hướng từ khoảng 30 phút **trước** tin.
- [Neuhierl và Weber](https://www.nber.org/papers/w24748): cổ phiếu trôi tiếp nhiều ngày sau bất ngờ FOMC. Mới đọc phần tóm tắt; mỗi năm chỉ 8 cuộc họp, và bản thử tương tự trên vàng (`gold_fomc_reaction_drift`) không đạt.

## Phép thử đề xuất

Khoảng lệch = dự báo của Fed Cleveland ngày làm việc trước tin trừ dự báo thị trường (từ lịch MT5), cho CPI và CPI lõi theo tháng, 2013–2019, khoảng 75 kỳ tin.

- **Bước 1, chưa đụng giá:** khoảng lệch có đoán được dấu của (số thật trừ dự báo thị trường) không? Dừng nếu tương quan không dương hoặc p từ 0,05 trở lên. Bài ECB cũng thấy một chỉ số giá trên mạng (PriceStats) đoán được bất ngờ CPI, nên cơ chế có cơ sở.
- **Bước 2, chỉ khi bước 1 đạt:** vào lệnh trước tin theo khoảng lệch ở vàng, EURUSD, USDJPY, chỉ số; luật chốt trước.
- **Độ nhạy:** với khoảng 75 kỳ và độ lệch chuẩn mỗi lệnh khoảng 0,5%, chỉ phát hiện được lãi trung bình từ khoảng 0,12% mỗi lệnh.
- Dữ liệu từ 2020 trở đi bị loại ngay khi đọc tệp, trước khi tính bất cứ gì.

## Cập nhật cùng ngày: đã tải hai nguồn, bước 1 chưa chạy

Quang duyệt tải số của Fed Cleveland và xuất lịch CPI từ MT5. Dữ liệu ở `D:\canopy_work\golden-forest\cpi_nowcast` (ngoài repo). Mã: [`mql5/ExportCpiCalendar.mq5`](../../mql5/ExportCpiCalendar.mq5) (chỉ đọc),
[`scripts/build_cpi_nowcast.py`](../../scripts/build_cpi_nowcast.py). Chưa đọc giá nào.

**Dự báo trong MT5 không phải dự báo thị trường, không dùng được:**

- Chỉ có cho 32/77 kỳ, từ tháng 5/2017.
- CPI tháng 1/2018: MT5 ghi 0,1%, trong khi [báo chí](https://www.ttnews.com/articles/consumer-prices-top-forecasts-sending-markets-tumbling) ghi các nhà kinh tế chờ 0,3%.
- Tương quan với số thật chỉ 0,16 (CPI) và -0,25 (CPI lõi). MetaQuotes nói cách tính là thông tin riêng.
- **Nếu cứ dùng, bước 1 sẽ đạt giả với tương quan 0,92**, chỉ vì số MT5 kém.

| Sai số (độ lệch chuẩn, điểm %) | CPI | CPI lõi |
|---|---|---|
| Fed Cleveland, ngày trước tin, 76 kỳ | **0,090** | 0,082 |
| Luôn đoán bằng trung bình | 0,218 | 0,081 |
| Lấy tháng trước | 0,247 | 0,105 |
| 32 kỳ có số MT5: Fed Cleveland / MT5 | 0,072 / 0,203 | 0,074 / 0,094 |

- CPI chung: Fed Cleveland dự báo rất tốt. **CPI lõi: không hơn một hằng số**, nên bước 1 chỉ dùng CPI chung.
- Số thật trong MT5 khớp số của Fed Cleveland (lệch tối đa 0,05, do làm tròn); ngày công bố khớp lịch dự án 77/77.

**Nguồn thay thế cho dự báo thị trường:** blog [Calculated Risk](https://www.calculatedriskblog.com/2013/12/schedule-for-week-of-december-15th.html) đăng "Schedule for Week" cuối tuần trước tin, có ghi đồng thuận cho CPI và CPI lõi.
Ngày đăng nằm trước tin nên kiểm được là số có trước. `robots.txt` trống. Cần đọc khoảng 77 bài, chưa làm, chờ Quang duyệt. Không nêu tên hãng khảo sát; số đăng có thể cũ hơn vài ngày so với đồng thuận cuối cùng.
