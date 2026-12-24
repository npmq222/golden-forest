# OI và khối lượng thật của futures CME (`T00030`, 2026-12-24): đóng

**Kết luận: không ô nào trong 42 ô giao dịch được.** Vị thế mở (OI) và khối lượng ngày của futures không cho biết đủ về hướng của FX, vàng, bạc, chỉ số Mỹ trong 1–5 ngày để bù phí. Danh mục giữ nguyên 4 nhánh.

- Mẫu: `oi_chg`, `oi_ret_prod`, `rel_volume` của Canopy.
- Script: [`fetch_databento_stats.py`](../../scripts/fetch_databento_stats.py), [`build_futures_oi.py`](../../scripts/build_futures_oi.py), [`explore_futures_oi_2012_2024.py`](../../scripts/explore_futures_oi_2012_2024.py). Luật commit `816fb5d`, trước mọi kết quả giá.
- Dữ liệu: Databento `statistics`, 12 futures, mọi kỳ hạn, 2010-06 đến 2024-12, giá báo 4,30 USD.

## Dữ liệu dùng được
- OI trùng báo cáo CFTC: trung vị tỷ lệ 1,0000 ở S&P, Nasdaq, Dow, vàng, EUR, JPY, khoảng 750 tuần mỗi mã.
- Sàn công bố và sửa số của phiên trước từ tối đến khoảng 12:30 New York; quyết định lúc 15:55 chỉ dùng số đã nhận. Kiểm nhân quả đạt.
- Kỳ hạn vừa đáo hạn còn nằm trong số liệu thêm một ngày, nên thay đổi OI chỉ tính trên các kỳ hạn có mặt cả hai ngày.

## Kết quả
7 tín hiệu × 2 thời gian giữ × 3 nhóm. 2012–2019 chọn chiều, 2020–2024 xác nhận.

| Bước | Số ô qua | May mắn cho khoảng |
|---|---|---|
| 1. p hai phía < 0,05 trên 2012–2019 | 1 | 2,1 |
| 2. Lặp lại trên 2020–2024 | 1 | 0,2 |
| 3. Có lãi sau phí ở cả hai giai đoạn | **0** | |

| Ô | ic 12–19 (p) | ic 20–24 (p) | Gộp, bp | Ròng, bp |
|---|---|---|---|---|
| `fx, vr5, 1 ngày`: 5 ngày giá đi mạnh kèm khối lượng cao thì hôm sau đi tiếp | +0,026 (0,007) | +0,031 (0,052) | +1,3 / +0,9 | **-0,9 / -1,3** |
| `index, vr5 đảo chiều, 5 ngày`: ngược lại ở chỉ số | +0,072 (0,130) | +0,070 (0,202) | +14,8 / +17,5 | +9,0 / +12,3 |

- p ở bảng là một phía sau khi chọn chiều.
- Ô chỉ số không qua bước 1. 62% số lệnh là mua, và mua giữ liên tục lãi gộp nhiều hơn (+23,2 / +27,7 bp), nên phần lớn lãi là đà tăng của chỉ số.
- OI theo Hong và Yogo (`oi5`, `oi20`) đổi dấu ở FX và chỉ số (giữ 5 ngày) giữa hai giai đoạn.
- 60% số ô cùng dấu ở hai giai đoạn, gần mức tung đồng xu.

Tính lại bằng code riêng (giờ New York tra trực tiếp, khối lượng cộng lại từ file gốc): khối lượng trùng 32.507/32.507 dòng, ic và lãi của cả hai ô trên trùng đến chữ số cuối.

## Lệnh khớp thật (bước 2, chưa mua): không nên mua
Tính từ biến động và phí 2015–2024, giờ 03:00–15:00 New York, ic tối thiểu để hoà vốn khi chỉ đánh 10% tín hiệu mạnh nhất:

| Mã | Phí khứ hồi, bp | Giữ 30 phút | 60 phút | 240 phút |
|---|---|---|---|---|
| EURUSD | 0,76 | 0,050 | 0,035 | 0,018 |
| XAUUSD | 2,69 | 0,107 | 0,075 | 0,038 |
| S&P 500 | 1,63 | 0,054 | 0,037 | 0,018 |

Dòng lệnh ước lượng từ báo giá trên EURUSD chỉ đạt khoảng 0,025 ở 5 phút và 0,011–0,021 ở 60 phút ([`explore_1m_tk_fx_2015_2019.md`](explore_1m_tk_fx_2015_2019.md)). Lệnh khớp thật phải tốt hơn ít nhất khoảng 2 lần mới hoà vốn, và nhiều hơn thế ở vàng.
