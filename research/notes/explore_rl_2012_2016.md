# Học tăng cường (RL) cho FX, vàng, chỉ số trong ngày và trong tuần (kiểm trên 2014–2016)

Code, báo cáo đầy đủ và sổ ghi: [`research/hunt_2026-12-23/rl/`](../hunt_2026-12-23/rl/). Sổ ghi trong repo đã bỏ chuỗi lãi lỗ từng ngày cho gọn.
6 mã, 26 đầu vào, phí thật, huấn luyện trên các năm trước năm kiểm, 5 lần khởi tạo. Không đọc giá 2017 trở đi. Sharpe hai bảng đầu đã được tính lại độc lập từ sổ ghi.

## Kết luận

1. **Không dùng RL để đoán hướng.** Không cách nào có lãi rõ sau phí, và không cách nào hơn chắc chắn mô hình thường cùng đầu vào.
2. **Nút thắt là lượng tín hiệu, không phải cách học.** Cài tín hiệu cỡ thực tế (ic 0,05 mỗi ngày) vào dữ liệu xáo trộn thì cả RL lẫn ridge đều không thu lại được với 26 đầu vào và 3 năm. Chỉ đưa đúng một đầu vào thì ridge thu lại 60% (dao động lớn, ±49).
3. RL có thể hữu ích ở câu hỏi **khi nào vào và ra lệnh**, khi đã có dự báo tốt kéo dài vài giờ. Mới thấy trên tín hiệu cài sẵn.

## Dữ liệu thật, Sharpe sau phí 2014–2016

| Cách | Trong ngày | Dữ liệu xáo trộn | Trong tuần | Dữ liệu xáo trộn |
|---|---|---|---|---|
| Tối ưu thẳng lãi, tuyến tính | -0,98 | -1,10 | +0,02 | -0,42 |
| Tối ưu thẳng lãi, MLP | -1,04 | -1,32 | +0,02 | -0,35 |
| DQN | -2,63 | -1,26 | -0,43 | -0,39 |
| PPO | -0,05 | -0,42 | -0,23 | -0,74 |
| FQI (biết phí chính xác) | -0,27 | -0,28 | -0,38 | -0,40 |
| Đối chứng: ridge và ngưỡng phí | -0,67 | -1,23 | -0,64 | -0,52 |
| Đối chứng: MLP và ngưỡng phí | -0,94 | -1,27 | -0,39 | -0,52 |

- Sai số của Sharpe ba năm là khoảng 0,58. PPO trông tốt vì gần như không giao dịch.
- Bandit chọn theo đà, ngược đà hay đứng ngoài: -0,42, ridge -0,68.

## Chọn lúc thoát lệnh

Giữ cố định 6 giờ: -1,08. RL (policy gradient): -0,42. MLP thường: -0,50. Dừng lỗ cố định: -1,22. Hơn giữ cố định gần 1 điểm cơ bản mỗi lệnh nhưng t chỉ khoảng 1, và lệnh vẫn lỗ.
Chỉ đáng thử lại trên nhánh đã có lãi.

## Giới hạn

- Mỗi cách một cấu hình nhỏ; PPO có thể chưa được huấn luyện đủ. Tín hiệu cài sẵn là tuyến tính nên có lợi cho ridge.
- Chưa đo khâu khớp lệnh, vì cần dữ liệu tick và lệnh thật của mình.
