# Sàng lọc 5 họ chiến lược trực giao `0`-ML mới (`Pillar 5–6`, `2015–2019`)

- **Phạm vi:** **CHỈ miền phát triển `2015–2019`** (cắt cứng `ts_ms < 2020-01-01`).
- **Bảo mật dữ liệu:** **0** lần đọc OOS `2020–2024`, **0** lần đọc holdout `2025+`, **0** ghi vào `research/trials.jsonl`, chi phí dữ liệu `\$0`.
- **Kiểm định kỹ thuật:** Long và Short luôn mô phỏng **riêng biệt** bằng bid/ask thật; mọi nhánh nội ngày `0` swap đều qua `assert rollovers(entry_ms, exit_ms) == 0`; múi giờ DST chuẩn `ZoneInfo`. Script: [`scripts/explore_pillar5_6_orthogonal_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_pillar5_6_orthogonal_2015_2019.py) (`114` cấu hình, lưu tại `data/derived/explore_pillar5_6_orthogonal_2015_2019.csv`).

---

## 1. Các họ BỊ LOẠI hoàn toàn trên `2015–2019` (`111 / 114`)

- **Họ 2 — Krohn-Mueller-Whelan (2024) Đảo chiều quanh giờ fixing FX (`0` swap):** **TẤT CẢ âm/hoà vốn** sau spread Dukascopy:
  - `WMR 16:00 London`: `-0,01 .. -2,61` (cả `all`, `|pre_z|>1`, `eom2`, `FX2/FX_G11`).
  - `ECB 14:15 CET`: `-0,77 .. -1,98`.
  - `NY 10:00 Option Cut` (cả fade & cont): `-0,62 .. -1,38`.
  - `Tokyo non-Gotobi`: `-0,28 .. +0,11` (`UJ z1: -1,15`); `AUDJPY Gotobi`: `-0,03`.
- **Họ 3 — Lou-Polk-Skouras (2019) OV vs RTH & tách phiên Vàng/Bạc NY:** **TẤT CẢ âm** (`OV_LONG US_IDX3: +0,06/-0,23/-0,36`, `RTH_SHORT: -0,18..-2,58`, `OV-RTH: -0,53..-3,22`, `Gold/Silver NY AM/PM: -0,46..-6,41`).
- **Họ 4 — Tồn kho dầu EIA (`222` sự kiện) & Pairs Mean-Reversion (`8` cặp):** `EIA_POST CONT/FADE: -0,82..+0,02`; `MR_20d/60d BASKET8: -2,01..-2,59` (`fut_0x` đã âm `-0,34..-0,95`).
- **Họ 5 — Lịch vi mô & phiên `BTCUSD`:** `FRI_PM_SAFE (-0,78..+0,24)`; `BTC Weekend/RTH/Asia (-0,43..-7,76)`.
  - *Cận ngưỡng duy nhất:* `F5b_TUE_POSTDN_US_IDX3_L` (`n=147, +0,60, nT3=+0,26, p=0,090, 4/5+`).
- **Họ 1 (phần bị loại):** `Pre-BoJ 24h` (`-0,21..+0,30`), `Pre-NFP/PPI/Retail/MAJ0830` (`-0,75..+0,20`), `FOMC Even-Week` (`LS: -0,22..-0,58`; `Even-L US_IDX3: +0,37, cE=+0,66` — thuần beta cổ phiếu).

---

## 2. Hai ứng viên `0`-ML xuất sắc vượt toàn bộ cổng kiểm định Dev (`3 / 114`)

*(Tiêu chí cứng: `sh_real ≥ +0,65`, `nT3_real ≥ +0,25`, `p_real < 0,05`, `≥ 4/5` năm dương, `max|corr| vs 4 nhánh PORT4 < 0,15`, `|corr_BHEQ| < 0,35`.)*

### A. **`F1a_PRE_ECB_24H_EU_EQ3_L`** — Pre-ECB 24h Drift (`prev 15:55 NY → ecb_ts - 5m`, `0` ML, `n=39`)
- **`EU_EQ3` (`DAX + EuroStoxx50 + CAC40`):** **`bp0 = +27,06 bp`**, **`sh (0x / mkp / real) = +1,31 / +1,29 / +1,27`**, **`nT3 = +1,03`**, **`p = 0,0020`**, **`5/5` năm dương `[+2,35, +0,30, +0,78, +1,25, +1,10]`**, **`corr_PORT4 = -0,03`, `max_c4 = +0,05`, `corr_BHEQ = +0,10`**.
- **Kiểm định đối chứng ngày thường (Red-Team `2015–2019`):** lan rộng khắp **4 chỉ số độc lập**!

| Chỉ số | ECB `n` | **`bp0` (med)** | Non-ECB CTRL `n` | CTRL `bp0` | **Chênh lệch (`p`)** | `yr_bp [15..19]` |
|---|---:|---|---:|---:|---|---|
| **`DEUIDXEUR`** | 39 | **`+24,24 bp`** (`+9,0`) | 1.157 | `-0,06 bp` | **`+24,30 bp (p=0,0044)`** | **`{71,7, 7,5, 3,1, 21,7, 15,1}` (5/5+)** |
| **`EUSIDXEUR`** | 39 | **`+28,49 bp`** (`+17,1`) | 1.155 | `-3,87 bp` | **`+32,36 bp (p=0,0002)`** | **`{73,8, 14,0, 8,1, 28,3, 16,4}` (5/5+)** |
| **`FRAIDXEUR`** | 39 | **`+28,45 bp`** (`+16,2`) | 1.161 | `-1,21 bp` | **`+29,66 bp (p=0,0018)`** | `{77,6, -3,0, 8,1, 36,2, 19,4}` (4/5+) |
| `GBRIDXGBP` | 39 | `+10,25 bp` (`+4,1`) | 1.163 | `-1,03 bp` | `+11,28 bp (p=0,0594)` | `{46,9, -11,6, -9,8, 1,5, 21,6}` |
| **`USA500IDXUSD`** | 39 | **`+14,04 bp`** (`+12,5`) | 1.158 | `-0,95 bp` | **`+14,98 bp (p=0,0013)`** | **`{35,5, -0,2, 3,9, 16,0, 13,2}` (4/5+)** |

### B. **`F1c_PRE_CPI_XAUUSD_L`** — Pre-CPI Safe-Haven Drift (`prev 15:55 NY → 08:25 NY`, `0` ML, `n=62`)
- **`XAUUSD`:** **`bp0 = +18,10 bp`** (`med +14,3`), **`sh (0x / mkp / real) = +1,28 / +1,25 / +1,21`**, **`nT3 = +0,94`**, **`p = 0,0035`**, **`4/5` năm dương `[+2,61, +0,46, -0,50, +1,50, +1,59]`**, **`corr_PORT4 = -0,01`, `max_c4 = +0,04`, `corr_BHEQ = -0,02`**.
- **Parity tick thật `fill.py`:** `n = 62`, **`corr = 0,999899`**, **`sh_tick = +1,282` vs `sh_m1 = +1,277`**.
- **Kiểm định đối chứng ngày thường (Red-Team `2015–2019`):**
  - **`XAUUSD`:** `+18,10 bp` vs CTRL `+0,44 bp` (**`diff = +17,66 bp, p = 0,0033`**).
  - **`XAGUSD` (kim loại chéo xác nhận cùng độ lớn!):** `+4,75 bp` vs CTRL `-13,09 bp` (**`diff = +17,84 bp, p = 0,0533`**).
  - *Cơ chế kinh tế rất rõ:* trú ẩn/hedge lạm phát trước giờ ra CPI (chứng khoán Mỹ & `USDJPY` đều âm nhẹ `-5,2..-6,9 bp` trước CPI). *(Cảnh báo: cần lưu ý hiệu chỉnh đa kiểm định `4 tin × 3 tài sản = 12` tổ hợp trong `F1c` → bắt buộc kiểm chứng OOS `2020–2024`!)*

---

## 3. Ghép thêm vào `PORT4` trên Dev (`2017–2019`, `≤ 2019-12-31`)

| Danh mục (`2017–2019`) | `InvVol120d` (`real`) | `p_sign` | `EW` (std-scaled) |
|---|---:|---:|---:|
| `PORT4_ONLY` (`FX2 + Gotobi + PF_CORE3 + BTC`) | `+1,722` | — | — |
| `PORT4 + PRE_ECB_24H_EU_EQ3` | **`+2,055`** | `0,0005` | **`+2,012`** |
| **`PORT4 + PRE_ECB_24H_EU_EQ3 + PRE_CPI_XAUUSD`** | **`+2,219`** | **`0,0005`** | **`+2,289`** |

## 4. Kết luận thẳng thắn

- Khám phá 114 giả thuyết `0`-ML mới cho thấy **chiến lược intraday quanh fixing khác (`WMR/ECB/NY10`) và mean-reversion/EIA đều chết sau phí CFD**, trong khi **dòng tiền trước tin ngân hàng trung ương & CPI** (`Pre-ECB EU_EQ3` và `Pre-CPI XAUUSD`) cực kỳ sạch, có đối chứng ngày thường rất mạnh (`p = 0,0002–0,0044`), lan truyền chéo đa tài sản và **hoàn toàn trực giao với cả 4 nhánh `PORT4` (`max|corr| ≤ 0,05`)**.
- **Bước khoa học tiếp theo:** đóng băng `0` ML hai nhánh **`F1a_PRE_ECB_24H_EU_EQ3_L`** (M1, vì chưa có tick `EUSIDX/FRAIDX` & `DEUIDX` sau 2013; dùng `events.csv` đã tự bắt đúng mốc đổi giờ `13:45→14:15 CET` năm 2022) và **`F1c_PRE_CPI_XAUUSD_L`** (100% tick thật `fill.py`), chạy **trial OOS `2020–2024` sạch (`dirty=False`, `trials.jsonl`)** để xem **`PORT5`/`PORT6`** có **vượt cứng cổng `> 2,0`** trước khi mở holdout `2025+` hay không.
