# golden-forest

Nghiên cứu định lượng trên CFD chỉ số Mỹ của Darwinex (`SPXm`, `NDXm`, `WS30`), dữ liệu tick L1 của Darwinex.

**Trạng thái (2026-12-18):** kế hoạch làm việc ở [research/PLAN.md](research/PLAN.md). Chưa có seal holdout và chưa tải
dữ liệu thị trường nào.

## Hiện có

| File | Nội dung |
|---|---|
| `src/goldenforest/calendar.py` | Lịch giao dịch New York (cuộn 17:00 NY, DST), ngày lễ liên bang Mỹ, ngày làm việc |
| `scripts/commit_hash.py` | Ghi SHA-256 của một file vào `research/commitments.jsonl` và đóng dấu OpenTimestamps |

```
pip install -e ".[dev]"
pytest
```
