# golden-forest

Nghiên cứu định lượng trên futures chỉ số Mỹ (CME `ES`, `NQ`, `YM`), dữ liệu Databento.

**Trạng thái (2026-12-18):** làm lại từ đầu. Kế hoạch nghiên cứu đang được viết lại. Chưa có seal holdout và
chưa tải dữ liệu thị trường nào.

## Lịch sử

Hai thiết kế trước đều bị bỏ trước khi phân tích bất kỳ dữ liệu thị trường nào:

- Dukascopy (seal `1f9e57a`, 2026-11-05): nguồn dữ liệu quá khó lấy. Tick đã tải một phần lên Google Drive
  (17,5 GiB, cùng 351 MiB tick NZDUSD của HistData.com), không dùng cho phân tích nào, và đã xoá ngày 2026-12-18.
- Darwinex CFD (seal `c0d4245`, 2026-11-17): chưa tải dữ liệu nào; chuyển sang futures CME qua Databento.

Lịch sử và code của hai thiết kế đó nằm ở repo lưu trữ (archive, chỉ đọc) của `npmq222`, commit `6ca72f1`
(lịch NY, cắt holdout, FRED/Cboe/COT, mô phỏng khớp lệnh, chính sách vị thế, feature). Khi kế hoạch mới cần
thì chép lại từ đó.

## Hiện có

| File | Nội dung |
|---|---|
| `src/goldenforest/calendar.py` | Lịch giao dịch New York (cuộn 17:00 NY, DST), ngày lễ liên bang Mỹ, ngày làm việc |
| `scripts/commit_hash.py` | Ghi SHA-256 của một file vào `research/commitments.jsonl` và đóng dấu OpenTimestamps |

```
pip install -e ".[dev]"
pytest
```
