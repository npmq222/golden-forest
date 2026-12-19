# golden-forest

Nghiên cứu định lượng trên CFD chỉ số Mỹ (S&P 500, Nasdaq-100, Dow), dữ liệu tick bid/ask của Dukascopy, kèm nến phút
của các thị trường liên quan làm feature.

**Trạng thái (2026-12-19):** kế hoạch làm việc ở [research/PLAN.md](research/PLAN.md). Holdout đã niêm phong
(`research/holdout_seal.json`). Đã tải miền phát triển 2011–2024; holdout chưa tải.

## Hiện có

| File | Nội dung |
|---|---|
| `src/goldenforest/calendar.py` | Lịch giao dịch New York (cuộn 17:00 NY, DST), ngày lễ liên bang Mỹ, ngày làm việc |
| `src/goldenforest/seal.py` | Đọc seal holdout; mốc cuối của thăm dò; tháng nào chạm holdout |
| `scripts/fetch_dukascopy.py` | Tải tick bid/ask từ S3 của Dukascopy sang Parquet theo tháng, manifest sha256 |
| `scripts/fetch_dukascopy_m1.py` | Tải nến 1 phút bid/ask của các mã feature |
| `scripts/commit_hash.py` | Ghi SHA-256 của một file vào `research/commitments.jsonl` và đóng dấu OpenTimestamps |

```
pip install -e ".[dev,fetch]"
pytest
```
