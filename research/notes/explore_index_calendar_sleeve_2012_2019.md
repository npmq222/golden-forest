# Nhánh lịch của chỉ số Mỹ: ba hiệu ứng gộp làm một (Dev 2012–2019)

Script [`explore_index_calendar_sleeve_2012_2019.py`](../../scripts/explore_index_calendar_sleeve_2012_2019.py), luật commit trước khi xem kết quả (`7443480`). Không mô hình, không tinh chỉnh, không đọc giá 2020+, không ghi trial.

## Kết luận

1. **Đạt cả hai điều kiện đã chốt**: Sharpe +1,10 so với mốc 90% +0,57 của lịch ngẫu nhiên; danh mục 4 nhánh 2017–2019 tăng trung bình 0,25.
2. **Bằng chứng vẫn yếu**, vì cả ba hiệu ứng được chọn từ chính dữ liệu này. Giá trị p 0,003 không tính tới việc chọn đó. Chỉ một lần chấm trên 2020–2024 mới trả lời được.
3. Riêng mức tăng của danh mục chưa có ý nghĩa thống kê: 16% lịch ngẫu nhiên cũng làm tăng ít nhất chừng đó.

## Luật giao dịch

Chỉ mua, S&P 500, Nasdaq, Dow mỗi mã một phần ba. Vào và ra lúc 15:55 New York.

| Hiệu ứng | Vào | Ra | Khối lượng |
|---|---|---|---|
| Thứ Hai giảm | thứ Hai, nếu giá giảm so với phiên trước | thứ Ba | theo mức giảm, tối đa 2 đơn vị |
| Trước ngày lễ | hai ngày làm việc trước ngày lễ | ngày làm việc liền trước lễ | 1 đơn vị |
| Tuần đáo hạn | thứ Sáu trước thứ Sáu thứ ba của tháng | ngày đáo hạn | 1 đơn vị cho cả tuần |

Phí: giá sau quyết định một phút, spread ít nhất bằng trung vị 2015–2019 (nến chỉ số cũ thiếu spread), phí qua đêm `cfd_real` (lãi suất 3 tháng + 2,5%).

## Kết quả sau phí

| | 2012–2019 | 2012–2016 | 2017–2019 |
|---|---|---|---|
| Sharpe | **+1,10** | +1,02 | +1,23 |
| Lịch ngẫu nhiên: trung bình / mốc 90% | +0,17 / +0,57 | +0,01 / +0,53 | +0,47 / +1,11 |
| p | 0,003 | 0,006 | 0,071 |
| Bỏ 3 ngày tốt nhất | +0,95 | +0,77 | +0,85 |

Từng năm 2012 → 2019: -0,36 / 1,26 / 2,13 / 0,24 / 1,34 / 0,46 / 1,43 / 1,58.

| Hiệu ứng | Lãi ròng mỗi lệnh, bp | Mua ngày bất kỳ, bp | Sharpe 2012–16 | Sharpe 2017–19 | Phần rủi ro |
|---|---|---|---|---|---|
| Thứ Hai giảm | +10,4 | +2,4 | +0,57 | +0,76 | 57% |
| Trước ngày lễ | +16,7 | +2,4 | +0,69 | +0,84 | 9% |
| Tuần đáo hạn | +35,0 | +12,8 | +0,75 | +0,86 | 34% |

- **Thị trường chung:** tương quan với S&P 500 là +0,42; bỏ phần đi theo thị trường, Sharpe còn +0,77.
- **Danh mục 2017–2019:** InvVol 2,17 → 2,35, EW 2,03 → 2,35. Tương quan với từng nhánh cũ trong khoảng ±0,06.
- **Không dựa vào một hiệu ứng:** bỏ từng cái, danh mục vẫn tăng 0,13 đến 0,22.
- Có vị thế khoảng một phần ba số ngày.

## Khác lần trước ở đâu

Lệnh thứ Hai một mình từng bị loại (InvVol 2,17 → 1,74). Ở đây bỏ DAX và gộp thêm hai hiệu ứng, nên có vị thế nhiều ngày hơn. Chưa kiểm vì sao InvVol đổi từ giảm sang tăng; đây là một lý do nữa để không dựa nhiều vào mức +0,25.
Mô hình gộp sự kiện từng không ủng hộ tuần đáo hạn; phép đó hỏi cả nhóm sự kiện có khác nhau hơn may rủi không, không phải hỏi riêng nhánh này.

## Đã kiểm

- Dựng lại từ nến phút gốc bằng mã riêng: 930 lệnh chung lệch tối đa 0,001 bp; Sharpe +1,09. Vài lệnh khác nhau do ngày thiếu giá và do bản dựng lại dừng sớm một ngày.
- Chạy thử với ngày ngẫu nhiên thay cho lịch thật: không đạt.
- Test: 118/118 qua.

## Kỳ vọng cho 2020–2024

Sharpe riêng thường giảm mạnh sau khi chọn. Với danh mục đang ở 1,71 và nhánh mới gần như không tương quan: nhánh đạt 0,5 thì danh mục khoảng 1,78; đạt 1,0 thì khoảng 1,98. Phải giữ nguyên mức 1,1 mới chạm 2,0.
