# Săn phương pháp FX, vàng, chỉ số trong ngày và trong tuần (tìm trên 2012–2016, kiểm một lần trên 2017–2019)

Bộ chấm chung [`feature_lab.py`](../../src/goldenforest/feature_lab.py) (lưới 5 phút, 19 mã, phí thật, mốc ngẫu nhiên bằng cách dời kết quả theo tuần).
Năm agent chỉ được giao dữ liệu đến 2016; code, báo cáo và sổ ghi ở [`research/hunt_2026-12-23/`](../hunt_2026-12-23/). Không đọc giá 2020+, không ghi trial, không có BTC.

## Kết luận

1. **Chưa có phương pháp nào đủ để giao dịch hay thêm vào danh mục.** 22 ứng viên, 4 đạt trên 2017–2019; riêng may mắn cho khoảng 2.
2. **Trong ngày: có tín hiệu thật nhưng nhỏ hơn phí.** Nửa giờ vừa qua đảo chiều nhẹ ở FX (dương ở cả ba năm 2017–2019 và 2012–2015; năm 2016 gần 0), lãi gộp 0,2 điểm cơ bản, phí khoảng 1,3.
3. Lệnh "thứ Ba đảo chiều" của chỉ số là ứng viên giao dịch được duy nhất: +13 điểm cơ bản mỗi lệnh sau phí, nhưng bỏ ba ngày tốt nhất thì Sharpe từ 0,73 còn 0,16.

## Kiểm trên 2017–2019

Đạt: ic > 0, p < 0,10 và dương ít nhất 2/3 năm. Luật commit trước khi agent nào báo (`1628b76`). Sau khi agent báo nhưng trước khi xem: thêm phép t cho lệnh cùng chiều mỗi ngày (`8a8a835`).

| Ứng viên | Giữ | ic 2012–16 | ic 2017–19 | p | Ròng, bp | |
|---|---|---|---|---|---|---|
| `halfhour_reversal`: FX đảo chiều sau 30 phút | 60 phút | +0,013 | +0,021 | 0,007 | -1,1 | đạt, vững cả khi tính số lần thử |
| `efficiency_switch_4h`: theo hoặc ngược 4 giờ qua, tuỳ giá chạy thẳng hay không | 240 phút | +0,016 | +0,019 | 0,020 | -1,8 | đạt |
| `turnaround_tuesday`: chỉ số giảm thứ Hai, mua cuối phiên | 1 ngày | +0,167 | +0,222 | 0,054 | +13,0 | đạt |
| `yield10_20d_equity`: lợi suất giảm 20 ngày, mua chỉ số | 5 ngày | +0,077 | +0,097 | 0,061 | +12,7 | đạt, 2017 âm |
| `fomc_day_drift` | 2 ngày | +0,182 | +0,134 | 0,102 | +20,2 | trượt sát |
| `tokyo_postfix_usdjpy` | 300 phút | +0,076 | +0,034 | 0,17 | -0,1 | |
| `preholiday` | 1 ngày | +0,296 | +0,348 | 0,18 | +26,7 | |
| `failed_break_5d` | 1 ngày | +0,049 | +0,035 | 0,18 | +0,7 | |
| `weekend_gap_fade` | 1 ngày | +0,195 | +0,056 | 0,20 | -3,5 | |
| `london_postfix_eurusd` | cuối phiên | +0,076 | +0,027 | 0,22 | -0,2 | |
| `gold_fomc_reaction_drift` (23 lệnh) | 1 ngày | +0,279 | +0,072 | 0,39 | +14,1 | |
| `putcall_extreme` | 5 ngày | +0,123 | +0,036 | 0,41 | +3,4 | |
| `news_shock_follow` | 1 ngày | +0,123 | +0,030 | 0,43 | -0,5 | |
| `silver_residual_revert_60m` | 60 phút | +0,026 | +0,002 | 0,44 | -16,0 | |
| `activity_mom_rev_fx` | cuối phiên | +0,022 | +0,006 | 0,47 | -1,9 | |
| `yield10_1d_usd_gold` | 2 ngày | +0,045 | +0,002 | 0,49 | -5,0 | |
| `wick_reject_20d` | 1 ngày | +0,067 | -0,004 | 0,53 | -2,6 | |
| `spx_lead_riskfx_1h` | 60 phút | +0,017 | -0,001 | 0,56 | -1,3 | |
| `gold_friday_haven_vix` | cuối phiên | +0,154 | +0,067 | 0,62 | +0,1 | |
| `fear_dip`: mua sau 3 ngày giảm khi VIX cao | 5 ngày | +0,297 | +0,050 | 0,62 | +10,6 | không hơn luôn mua |
| `gold_noise_band_active` | cuối phiên | +0,103 | -0,020 | 0,63 | -5,1 | |
| `vix_stretch` | 5 ngày | +0,252 | +0,029 | 0,69 | +23,4 | không hơn luôn mua |

Lần chấm đầu bỏ sót `gold_fomc_reaction_drift` vì đòi 30 lệnh; hạ còn 20 rồi chấm lại, các dòng khác không đổi.

## Đưa vào mô hình

Ridge và LightGBM, mỗi loại một cấu hình, huấn luyện đến trước năm kiểm. Giữ lại nếu ic tăng ở cả hai và khoảng 90% của mức tăng trên 0 ở ít nhất một.

| Kỳ hạn | ic ridge, không / có | ic LightGBM, không / có | Kết luận |
|---|---|---|---|
| 60 phút, FX | +0,020 / +0,023 | +0,023 / +0,021 | bỏ: đầu vào cũ đã chứa nó |
| 240 phút, 9 mã | +0,006 / +0,016 | +0,003 / +0,009 | giữ làm feature |
| 1 ngày, chỉ số | -0,041 / -0,020 | -0,011 / +0,004 | giữ làm feature |
| 5 ngày, chỉ số | +0,005 / +0,025 | -0,036 / -0,027 | bỏ |

**Không mô hình nào có lãi sau phí** (ròng -0,4 đến -9,3 bp mỗi lệnh), kể cả hai dòng "giữ". Ở 240 phút và 1 ngày, ic của mô hình có feature vẫn chưa khác mốc ngẫu nhiên (p 0,14–0,67).

## Danh mục, 2017–2019

| | InvVol | EW |
|---|---|---|
| 5 nhánh cũ | +2,50 | +2,41 |
| Bỏ BTC | +2,17 | +2,03 |
| Bỏ BTC, thêm thứ Ba đảo chiều | +1,74 | +2,13 |

Trung bình giảm 0,17 nên không thêm (luật cần tăng 0,05). InvVol giảm vì nhánh thưa có nhiều tháng gần như không lệnh, độ biến động trông rất thấp, nên bị dồn tỷ trọng ngay trước lệnh lớn.

## Đã thử và hỏng (2012–2016)

- Phá vỡ: đầu phiên, vùng nhiễu, phạm vi châu Á, NR7, số tròn. VWAP, pivot, value area, ba nhịp đẩy.
- Lệch so với các cặp khác hoặc so với USD, PCA, Nasdaq so với S&P, DAX so với EuroStoxx. Dầu dẫn CAD, S&P dẫn FX, lợi suất dẫn USDJPY.
- Mùa vụ theo giờ và theo thứ, đóng vị thế thứ Sáu, dòng tiền phòng hộ giờ cuối của chỉ số (gần hoà vốn).

## Giới hạn

- 2017–2019 đã dùng nhiều lần cho các nhánh khác, nhưng 22 ứng viên này thì chưa từng được xem ở đó.
- Ba năm chỉ phát hiện được tín hiệu khá mạnh: ứng viên trượt là "chưa thấy", không phải "không có". CFD chỉ số trước 2015 có dữ liệu kém.
- Phí swap là ước lượng chung 0,6 bp mỗi đêm. Agent đọc tài liệu qua tóm tắt.
