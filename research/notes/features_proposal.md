# Đề xuất feature và mã mở rộng (2026-12-20)

Trạng thái: **đề xuất, chưa dựng.** Thứ tự đã thống nhất với Quang: dựng module feature → đo IC và gom cụm feature
trên 2015–2019 → CV có purge chỉ trong 2015–2019 → chỉ cấu hình có tín hiệu ổn định mới lên trial (chấm OOS).
Kết quả mô tả `describe_2015_2019.md`: không có lợi thế vô điều kiện, biến động sau sự kiện bằng 3–25 lần chi phí,
nên lợi thế (nếu có) nằm ở điều kiện, là việc của feature.

Nguyên tắc: mọi feature chỉ dùng dữ liệu trước thời điểm quyết định T + d; số liệu ngày theo `available_ms`; giá và
lợi nhuận đo theo σ của chính mã, không dùng mức giá tuyệt đối.

## 1. Nhóm feature cơ bản

1. **Mô tả sự kiện:** họ và loại tin, theo lịch hay bất thường; độ lớn cú sốc (|r5| / mức thường lệ, range nến);
   dạng đường giá trong d phút (biến động T → T + d theo σ, quãng chạy xa nhất, tỷ lệ đã hồi); giờ NY, thứ, phút từ
   lúc mở cash.
2. **Trạng thái mã trước sự kiện:** σ 60 phút, σ ngày, tỷ lệ σ ngắn/dài (5m/60m, 60m/5 ngày); lợi nhuận 15 phút,
   60 phút, 1 ngày, 5 ngày theo σ; khoảng cách tới đỉnh/đáy ngày, tới giá đóng hôm trước, gap qua đêm.
3. **Vi cấu trúc từ tick:** spread so với thường lệ cùng giờ; số tick 1 và 5 phút so với thường lệ (họ E); tỷ lệ cập
   nhật ask/bid; chênh lệch `bid_vol`/`ask_vol` (chỉ có ý nghĩa với FX, xem mục 4).
4. **Liên thị trường tại T:** lợi nhuận cùng cửa sổ của các mã giao dịch và mã feature; số mã cũng sốc trong cụm;
   độ vênh Nasdaq/S&P, vàng/DXY.
5. **Số liệu ngày:** VIX, VXN (mức, phân vị 1 năm, đổi 5 ngày); lợi suất 3 tháng, 2 năm, 10 năm, độ dốc, đổi 5 ngày;
   COT vị thế ròng nhóm đầu cơ theo z-score 3 năm. Không dùng put/call (chỉ đến 2019).
6. **Lịch:** số tin trong ngày, có tin sắp ra trong horizon; tuần FOMC, số ngày đến FOMC; đáo hạn quyền chọn (thứ Sáu
   tuần 3), cuối tháng, cuối quý.
7. **Lịch sử sự kiện gần đây:** số cú sốc trước đó trong ngày; kết quả 5 sự kiện cùng họ gần nhất đã đóng trước T.

Trial ML đầu dự kiến dùng nhóm 1, 2, 4; thêm dần 3, 5, 6, 7 (mỗi lần thêm là một trial).

## 2. Kế thừa từ canopy (`D:\Projects\canopy\src\tradebars`)

Nguyên cách tính, đổi đầu vào sang mid từ tick:
- `features.py`: `sigma` (EWMA) và đo mọi giá theo σ nến trước; `ret_x`, `lvl_x`; `mom_n` (3, 12, 48, 144, 288 nến);
  `dd_high_n`, `up_low_n`, `range_pos_n`; `vol_short`, `up_var_share`, `sigma_chg`; tiến độ phiên Á/Âu/Mỹ theo giờ
  địa phương.
- `interbar/`: Ehlers super smoother, decycler, roofing filter, Hurst, autocorrelation periodogram, even better sine
  wave, adaptive bandpass.
- `context.py`: `prior_spikes`, `events_per_day`. `costs.py`: `cost_total_sigma` (ở đây: spread + phí, chia σ).

Thay thế (CFD chỉ có quote, không có lệnh khớp):
- `rel_volume` → số tick mỗi phút so với thường lệ cùng giờ.
- `flow_n` → tick rule (mid tăng = mua, giảm = bán), hoặc chênh lệch `bid_vol`/`ask_vol` (FX).
- `impact_n` (Kyle λ) → hồi quy lợi nhuận theo dòng tick có dấu.
- Feature BTC (yếu tố thị trường) → S&P; DXY tổng hợp cho FX và vàng.
- Funding, premium, open interest → không có intraday; gần nhất là COT theo tuần.

Không kế thừa: lệnh lớn, sweep (cần lệnh khớp), tuổi niêm yết.
Kinh nghiệm canopy: các hệ tốt nhất có meta-model XGB đặt trên mô hình gốc (`meta_xgb@…`); nên thử khi vào trial.

## 3. Nhóm feature mở rộng

8. **Liên thị trường mở rộng:** tỷ lệ vàng/bạc, vàng/đồng; chênh lệch Brent–WTI; giỏ carry (AUDJPY, MXN, ZAR); độ
   phân tán lợi nhuận giữa các ETF ngành; tương quan trượt 1 và 5 ngày với S&P và DXY và mức đổi của nó; beta trượt
   với S&P và phần lợi nhuận riêng.
9. **Lead-lag:** lợi nhuận 1, 5, 15 phút của mã hay đi trước (CFD chỉ số so với ETF, GDX so với vàng, AUDJPY so với
   chỉ số, cổ phiếu lớn so với Nasdaq); độ vênh hiện tại theo σ.
10. **Theo phiên:** lợi nhuận và biên độ phiên Á, phiên Âu trước khi Mỹ mở; gap so với đóng cash hôm trước; biên độ
    30 phút đầu cash; vị trí so với đỉnh/đáy phiên trước.
11. **Hình dạng phản ứng đầu** (họ A, B): biến động phút đầu so với cả d phút; số lần đổi hướng; độ chạy ngược xa
    nhất; spread và tần suất tick lúc tin ra so với thường lệ; mức đồng thuận giữa các mã theo hướng vĩ mô (USD tăng
    thì vàng giảm và chỉ số giảm…).
12. **Số liệu ngày mở rộng** (FRED, đã có `FRED_API_KEY`): `BAMLH0A0HYM2` (chênh lệch lợi suất trái phiếu rủi ro
    cao), `T5YIE`, `T10YIE` (lạm phát kỳ vọng), `NFCI` (tuần), `STLFSI4` (tuần), `USEPUINDXD` (bất định chính sách,
    ngày); biến động thực theo ngày từ tick; VIX trừ biến động thực.
13. **Lịch mở rộng:** đấu giá trái phiếu Mỹ 13:00 NY (lịch TreasuryDirect; cũng có thể là một họ sự kiện); ngày cân
    bằng lại chỉ số (thứ Sáu tuần 3 tháng 3, 6, 9, 12); mùa báo cáo kết quả (suy từ gap cổ phiếu lớn).
14. **Chế độ thị trường:** Hurst và tự tương quan lợi nhuận 5 phút trong 1–5 ngày; efficiency ratio; số lần cắt qua
    VWAP-tick trong ngày.

## 4. Volume trong dữ liệu Dukascopy

Là lượng chào ở giá bid/ask tốt nhất (đơn vị triệu), một mức giá, không phải khối lượng khớp; không có độ sâu.
- EURUSD, USDJPY: khá thật (1.200–2.500 giá trị khác nhau mỗi tháng, trung vị khoảng $1–1,5 triệu).
- Vàng: nửa tượng trưng (170–260 mức, khoảng 180–370 oz).
- Chỉ số Mỹ: gần như tượng trưng (10–100 mức cố định mỗi tháng, có giá trị 0 năm 2022).
Dùng được: kiểm cỡ lệnh nhỏ hơn lượng chào (luôn đúng với cỡ lệnh cá nhân); feature chênh lệch lượng chào cho FX.
Không dùng được: giả lập ăn sâu sổ lệnh, vị trí hàng đợi (đã thay bằng quy tắc xuyên 1 tick).

## 5. Mã mới đề xuất tải (chỉ làm feature; nến phút bid/ask 2011–2024)

Năm bắt đầu kiểm 2026-12-20 bằng liệt kê thư mục và thử một ngày nến phút (tháng 6/2016 và 6/2021):

| Nhóm | Mã | Có từ |
|---|---|---|
| Kim loại | `XAGUSD`, `COPPERCMDUSD` | 2011, 2012 |
| Năng lượng | `BRENTCMDUSD`, `GASCMDUSD` | 2011, 2012 |
| FX rủi ro | `AUDJPY`, `USDMXN`, `USDZAR`, `USDCNH` (2012), `NZDUSD` | 2011 |
| FX chéo | `EURJPY`, `GBPJPY`, `EURCHF`, `USDNOK` | 2011 |
| Chỉ số ngoài Mỹ | `FRAIDXEUR`, `ESPIDXEUR`, `AUSIDXAUD` | 2011 |
| ETF Mỹ (giờ Mỹ) | `XLFUSUSD`, `XLKUSUSD`, `XLEUSUSD`, `GLDUSUSD`, `GDXUSUSD`, `EEMUSUSD`, `FXIUSUSD`, `VXXUSUSD`; `IEFUSUSD` | 2017; 2018 |
| Cổ phiếu lớn | `AAPLUSUSD`, `NVDAUSUSD`, `MSFTUSUSD`, `AMZNUSUSD` | 2017 |
| Trái phiếu ngoài Mỹ | `BUNDTREUR`; `UKGILTTRGBP`, `J10YRTRJPY` | 2016; 2017 |

Không có nến phút trong các năm dev: `VOLIDXUSD` (VIX CFD), `XPTCMDUSD` (platinum). `KREUSUSD`, `SMHUSUSD` chỉ từ
2020 (bỏ). Ước 2–3 GB, chi phí S3 dưới $0,40. **Chưa được duyệt tải.**
Cần tải thêm (chưa duyệt): tick DAX (`DEUIDXEUR`) 2014–2024 để backtest DAX (hiện chỉ có tick 2011–2013), khoảng
1–2 GB, dưới $0,20.
