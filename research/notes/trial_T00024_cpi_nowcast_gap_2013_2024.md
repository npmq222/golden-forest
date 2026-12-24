# Dự báo CPI của Fed Cleveland so với đồng thuận: đóng (`T00024`, 2026-12-24)

**Kết luận: không giao dịch được.** Đến 2019 khoảng lệch có đoán được một phần bất ngờ CPI, nhưng vào lệnh theo nó vẫn lỗ; từ 2020 thì cả khả năng đoán cũng mất.

- Script: [`explore_cpi_nowcast_gap_2013_2024.py`](../../scripts/explore_cpi_nowcast_gap_2013_2024.py). Luật commit ở `6fd53bd` trước khi xem kết quả; sau đó chỉ sửa hai lỗi kỹ thuật (so giờ đăng bài, gọi hàm nạp chỉ số).
- Dữ liệu: 136 kỳ CPI, 2013-09 đến 2024-12, ở `D:\canopy_work\golden-forest\cpi_nowcast`. Dựng bằng `fetch_cpi_consensus.py`, `build_cpi_nowcast.py`, `build_cpi_consensus.py`.
- Khoảng lệch = dự báo Fed Cleveland (ngày trước tin) trừ đồng thuận (blog Calculated Risk, phần lớn đăng tối trước tin). Chỉ dùng CPI chung theo tháng.

## Bước 1: đoán bất ngờ, không dùng giá

| | 2013–2019 | 2020–2024 |
|---|---|---|
| Số kỳ | 76 | 60 |
| Tương quan khoảng lệch với bất ngờ | **+0,31** (p 0,0035) | **-0,21** (p 0,95) |
| Kỳ lệch từ 0,05 trở lên: đúng dấu / sai dấu / không bất ngờ | 7 / 2 / 10 | 11 / 15 / 15 |
| Sai số: đồng thuận / Fed Cleveland | 0,094 / 0,090 | 0,161 / 0,206 |

## Bước 2: vào lệnh khi lệch từ 0,05 trở lên

Vàng, EURUSD, USDJPY, chia theo nghịch đảo biến động, đã trừ spread và phí. Lãi trung bình mỗi kỳ (bp):

| Cửa sổ (giờ New York) | 2013–2019 (18 kỳ) | 2020–2024 (40 kỳ) |
|---|---|---|
| **08:25 → 09:30 (chính)** | **-4,1** (p 0,71) | **-5,1** (p 0,66) |
| 15:55 hôm trước → 08:25 | -3,8 | -12,7 |
| 15:55 hôm trước → 09:30 | -7,1 | -16,8 |
| 08:25 → 15:55 | +1,7 (p 0,40) | -12,2 |
| Nếu biết trước bất ngờ thật, 08:25 → 09:30 | +6,8 | +35,8 |

Tính lại bằng mã riêng từ dữ liệu phút dựng từ tick: `-4,17` và `-4,99`.

## Lưu ý

- Dev chỉ có 18 lệnh, nên không loại được một lợi thế nhỏ. Nhưng đến 2019, ngay cả người biết trước bất ngờ cũng chỉ lãi 6,8 bp mỗi kỳ, nên không còn chỗ cho dự báo không hoàn hảo.
- Đồng thuận trên blog từ 2020 có lỗi: cả 5 kỳ tôi nghi ngờ đều lệch 0,1–0,2 so với báo chí (2020-05, 2020-06, 2022-11, 2023-01, 2024-04). 5 kỳ đến 2019 đã kiểm đều khớp.
- Trước giờ tin 2020–2024, giá đi **ngược** khoảng lệch (-12,7 bp). Không đảo dấu để giao dịch: thấy sau khi chấm, và đến 2019 không có dấu hiệu đó sau phí.
- Khi thử nguồn blog, máy chủ trả thêm các bài cuối 2025 đến đầu 2026, trong đó có đồng thuận CPI của hai kỳ. Không có giá, không dùng ở đâu.
