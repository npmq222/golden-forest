# Nhánh lịch chỉ số Mỹ trên 2020–2024 (2026-12-24, `T00022`, `T00023`): không đạt, đóng

Commit `ea7fab8`, script `scripts/run_trial_index_calendar_oos.py`; luật commit trước khi chạy. Nghiên cứu trước đó: [`explore_index_calendar_sleeve_2012_2019.md`](explore_index_calendar_sleeve_2012_2019.md).

## Kết luận

1. **Trượt cả hai điều kiện.** Sharpe +0,33, dưới mốc 90% +0,70 của lịch ngẫu nhiên; danh mục tăng 0,046, dưới mức 0,05.
2. **Sharpe rơi từ 1,10 (Dev) xuống 0,33.** Bỏ phần đi theo S&P 500 còn 0,09; bỏ 3 ngày tốt nhất còn -0,03.
3. **Danh mục giữ nguyên 4 nhánh** (`T00021`, +1,71 / +1,50).

## Kết quả sau phí, `cfd_real`

| | 2012–2019 | 2020–2024 |
|---|---|---|
| Nhánh lịch, Sharpe | +1,10 | **+0,33** (khoảng 95% -0,51 đến 1,22) |
| Lịch ngẫu nhiên: trung bình / mốc 90% | +0,17 / +0,57 | +0,18 / +0,70 |
| p | 0,003 | 0,35 |

Từng năm 2020 → 2024: 0,55 / 0,57 / -1,31 / 1,41 / 0,35.

| Danh mục 2020–2024 | 4 nhánh | thêm nhánh lịch | Từng năm khi có nhánh lịch |
|---|---|---|---|
| InvVol | +1,71 | +1,77 | 3,06 / 0,03 / 1,55 / 1,66 / 3,05 |
| EW | +1,50 | +1,54 | 2,55 / -0,94 / 1,94 / 0,72 / 3,46 |

| Hiệu ứng | Lệnh | Lãi ròng mỗi lệnh, bp | Mua ngày bất kỳ, bp | Sharpe |
|---|---|---|---|---|
| Thứ Hai giảm | 132 | +25,9 | +3,5 | +0,50 |
| Trước ngày lễ | 47 | +19,3 | +3,5 | +0,66 |
| Tuần đáo hạn | 60 | **-43,4** | +15,4 | -0,54 |

**Không bỏ tuần đáo hạn rồi giữ hai hiệu ứng kia.** Đó là chọn theo chính kết quả 2020–2024, và luật đã chốt là không chỉnh rồi chấm lại. Tuần đáo hạn cũng là hiệu ứng mà mô hình gộp sự kiện
từng không ủng hộ, nên bài học là nên coi trọng cảnh báo đó hơn.

## Đã kiểm

- Bảng giá mới trùng bảng Dev đến 2019; script tái lập Sharpe Dev +1,101 và `T00021` trước khi chấm.
- Tính lại 2020–2024 từ nến phút gốc bằng mã riêng: Sharpe +0,325 và lãi trung bình từng hiệu ứng trùng khớp.
- Không đọc giá từ 2025. Ngày lễ gồm Juneteenth từ 2022.
- Test: 118/118 qua.
