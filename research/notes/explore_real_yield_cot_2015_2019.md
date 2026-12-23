# Lợi suất thực và COT cực đoan (Dev 2015–2019, 0 ML): kết quả âm

Script: [`scripts/explore_real_yield_cot_2015_2019.py`](../../scripts/explore_real_yield_cot_2015_2019.py). Lưới 132 ô định trước khi chạy,
`continuous_sim`, vol mục tiêu 10%, buffer 0,10. Không đọc 2020+, không ghi trial. Kiểm nhân quả: cắt bỏ dữ liệu về sau không
làm đổi tín hiệu.

`p_shift`: dịch vòng tín hiệu 1.000 lần, trên PnL gộp. `p_family`: so với ô tốt nhất của cả họ trong mỗi lần dịch.

## Lợi suất thực (`y10 − T10YIE`), 36 ô

Luật: lợi suất thực giảm trong L ngày thì mua vàng, TLT, IEF (L = 10/20/60; dấu hoặc `|z| > 1`; hai chiều hoặc chỉ mua).

- Tốt nhất: vàng, L=20, theo dấu, hai chiều: `cfd_real` `+0,50`, `p_shift` 0,02, **`p_family` 0,56**.
- Không có vùng ổn định: L=10 `-0,43`, L=15 `+0,03`, L=20 `+0,50`, L=25 `+0,24`, L=40 `-0,09`. Trễ thêm một ngày còn `-0,16`.
- Đúng luật trong đề xuất (chỉ mua khi giảm mạnh, L=20): vàng `+0,01`, TLT `-0,25`, IEF `-0,60`.
- TLT chỉ có từ 2017, IEF từ 2018, nên hai mã này là kiểm tra yếu.

## COT cực đoan, đi ngược đám đông, 96 ô

Luật: vị thế ròng phi thương mại / OI có `|z| > 1,5 / 1,8 / 2,0` (cửa sổ 52 hoặc 156 tuần), giữ 10 hoặc 20 ngày.

- Rổ 7 thị trường: 11/12 ô âm ở `cfd_real`, tốt nhất `+0,06`. Đúng luật đề xuất (52 tuần, 1,8): `+0,06` (H10), `-0,09` (H20).
- Đơn mã: Nasdaq, USDJPY và dầu có vài ô `+0,5..+0,7`, nhưng **`p_family` ≥ 0,51** ở mọi ô. Nasdaq và USDJPY dương với cửa sổ 52
  tuần và mất ở 156 tuần. EURUSD và Dow âm ở cả 12 ô.

## Kết luận

Đóng cả hai hướng, không đưa ứng viên nào sang 2020–2024. Đây là bằng chứng "không thấy", không phải "không có": 5 năm chỉ phát
hiện được Sharpe từ khoảng 0,8–1,0 trở lên.
