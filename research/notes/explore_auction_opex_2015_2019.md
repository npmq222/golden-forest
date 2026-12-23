# Đấu giá trái phiếu Mỹ và tuần đáo hạn quyền chọn (Dev 2015–2019, 0 ML)

Script: [`explore_auction_opex_2015_2019.py`](../../scripts/explore_auction_opex_2015_2019.py) (60 ô, lưới và hướng lệnh định trước),
[`check_auction_opex_2011_2019.py`](../../scripts/check_auction_opex_2011_2019.py) (kiểm chứng), [`build_auctions.py`](../../scripts/build_auctions.py)
(lịch từ api.fiscaldata.treasury.gov, miễn phí, 2011–2024, chỉ lịch). Không đọc giá 2020+, không ghi trial.

Khớp M1 bid/ask, phí, swap `cfd_real`. `p_date`: dời ngẫu nhiên ngày sự kiện trong từng tháng, 2.000 lần. `p_family`: so với ô tốt nhất
của cả họ. Bỏ phiên 10 năm 2019-06-21 (11:00, công bố ngay trong ngày). 6/61 phiên 10 năm được công bố sau ngày vào lệnh PRE3; ô
`10Y|PRE3` vì vậy hơi lạc quan.

## Đấu giá 10 và 30 năm (48 ô): chưa đủ bằng chứng

- TLT quanh phiên 30 năm đúng lý thuyết ở cả 4 cửa sổ: bán trước 3 ngày `+1,03`, trước 1 ngày `+1,12`, mua sau phiên trong ngày `+1,00`,
  giữ 3 ngày `+0,74`. Nhưng chỉ `n=35` từ 2017, `p_family` 0,24–0,75, và phần bán trước 3 ngày chủ yếu nhờ 2019.
- Lợi suất 10 năm của Bộ Tài chính, phiên 30 năm 2011–2016 (`n=72`): trước phiên `+0,5 bp` (`p_date` 0,16), ngày đấu giá `-0,2 bp`, sau
  phiên `+0,9 bp` (`p_date` 0,12). Hai đoạn đúng dấu nhưng yếu, không xác nhận.
- USDJPY, EURUSD, vàng, S&P: không có mẫu nhất quán.
- Kết luận: để theo dõi, không đưa đi chấm.

## Tuần đáo hạn (thứ Sáu thứ ba): ứng viên yếu nhưng lặp lại

Mua chỉ số 15:55 thứ Sáu tuần trước, bán 15:55 ngày đáo hạn.

| | n | bp ròng | Sharpe | bỏ 3 lệnh tốt nhất | p_date | p_family |
|---|---|---|---|---|---|---|
| S&P 500 | 60 | +30,6 | +0,59 | +0,24 | 0,05 | 0,28 |
| Nasdaq | 59 | +42,7 | +0,62 | +0,28 | 0,18 | 0,67 |
| Dow | 60 | +31,1 | +0,57 | +0,25 | 0,09 | 0,39 |

- 4/5 năm dương, 2018 âm (`-32 bp` với S&P). Tuần sau đáo hạn, đêm và ngày đáo hạn: không có gì.
- Năm 2011–2014 (giá giữa, chưa phí): S&P `+56 bp` so với `+23` ở ngày ngẫu nhiên (`p_date` 0,064); Dow `+51` so với `+16` (0,055);
  Nasdaq không lặp lại (`+33` so với `+39`).
- Không phải trôi giá trước FOMC: tuần không có FOMC vẫn `+44 bp` (S&P, `n=74`, t=2,4).
- Khoảng 1/3 lợi nhuận gộp là do thị trường tăng chung.
- Cạnh 5 nhánh cũ (Dev 2017–2019): tương quan `-0,06..+0,04`; EW `+2,0 → +2,1`, trong mức nhiễu.

Nếu chấm 2020–2024: dùng EW cả 3 chỉ số, để không chọn chỉ số theo kết quả.
