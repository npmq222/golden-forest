# golden-forest

Nghiên cứu định lượng trên futures chỉ số Mỹ (CME `ES`, `NQ`, `YM`), dữ liệu Databento.

**Trạng thái (2026-12-18):** làm lại từ đầu. Kế hoạch nghiên cứu đang được viết lại. Chưa có seal holdout và
chưa tải dữ liệu thị trường nào.

## Hiện có

| File | Nội dung |
|---|---|
| `src/goldenforest/calendar.py` | Lịch giao dịch New York (cuộn 17:00 NY, DST), ngày lễ liên bang Mỹ, ngày làm việc |
| `scripts/commit_hash.py` | Ghi SHA-256 của một file vào `research/commitments.jsonl` và đóng dấu OpenTimestamps |

```
pip install -e ".[dev]"
pytest
```
