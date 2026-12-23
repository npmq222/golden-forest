# Bán phần bù rủi ro biến động bằng VIX futures (Dev 2007-06 đến 2019-11): đóng

Script [`explore_vix_premium_2007_2019.py`](../../scripts/explore_vix_premium_2007_2019.py), dữ liệu [`fetch_vix_futures.py`](../../scripts/fetch_vix_futures.py)
(Cboe, miễn phí, 184 hợp đồng tháng đáo hạn đến 2019-12). Luật commit ở `25c6e0c` trước khi chạy. Không đọc giá 2020+, không ghi trial.

## Kết luận

**Đóng theo luật dừng.** Bán VIX futures có lãi, nhưng phần lãi đó là tiền công chịu rủi ro cổ phiếu: bỏ phần đi theo S&P thì lỗ. Mô hình dự báo không giúp gì.

| | CURVE, theo đường cong | MODEL, theo dự báo | ALWAYS, luôn bán (mốc so) |
|---|---|---|---|
| Giai đoạn | 2007-06 đến 2019-11 | 2014-01 đến 2019-11 | 2007-06 đến 2019-11 |
| Sharpe ròng (khoảng 90%) | **+0,47** (+0,03 đến +0,99) | **+0,07** (-0,49 đến +0,86) | +0,42 (-0,04 đến +0,95) |
| Nửa đầu / nửa sau | +0,99 / +0,06 | +0,27 / -0,10 | +0,59 / +0,28 |
| Đã trừ phần theo S&P, từ 2012-10 (MODEL: từ 2014) | **-0,47** | **-0,27** | -0,39 |
| Lỗ sâu nhất, ở mức biến động khoảng 9–10%/năm | 21% | 18% | 24% |
| Ngày tệ nhất (2018-02-05) | -14,2% | -14,2% | -14,2% |
| p của việc chọn thời điểm | 0,16 | 0,66 | |
| **Luật dừng** | không đạt (0,47 < 0,50; phần riêng âm) | không đạt | |

- Trên 2014–2019: CURVE `+0,01`, MODEL `+0,07`, ALWAYS `+0,21`. MODEL hơn CURVE 0,07, khoảng 90% từ -0,23 đến +0,35.
- Thêm vào 5 nhánh (2017–2019): InvVol `+2,50` còn `+2,40` (CURVE) hoặc `+2,26` (MODEL); EW `+2,41` còn `+2,18` / `+2,21`. Tương quan gần 0 nhưng bản thân nhánh không có lãi trong ba năm này.

## Đã kiểm

- Viết lại CURVE bằng code khác: Sharpe gộp `+0,56` so với `+0,54`, tương quan `0,995`.
- Hồi quy theo S&P, 2012-10 đến 2019-11: phần riêng `-2,7%`/năm (t `-0,9`), nên là "không có", chưa phải "chắc chắn âm".
- VXX thật (Dukascopy, 2017–2019): tương quan ngày `0,84` với hợp đồng đang giữ, trung bình ngày `-0,12%` so với `-0,11%` (giờ chốt lệch 20 phút).
- Xem sau khi có kết quả, không dùng để quyết: giữ hợp đồng còn ít nhất 5 / 15 phiên cho `+0,36` / `+0,45`, phần riêng `-0,59` / `-0,34`. Bỏ ngày 2018-02-05 thì Sharpe
  lên `+0,68` nhưng phần riêng vẫn âm (`-0,30`). Kết luận không dựa vào một ngày.
- Test: 113/113.

## Giới hạn

- Phần trừ S&P chỉ đo được từ 2012-10, vì trước đó không có giá S&P trong kho.
- MODEL thiếu dự báo ở 47 phiên (đứng ngoài).
- Chỉ thử vị thế bán. Mua biến động khi rẻ, chênh lệch kỳ hạn và quyền chọn chưa thử.
