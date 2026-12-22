# Thăm dò nhánh `0-swap` tick thật (`M1–M3`) + Tái thiết kế Nhãn × Phương pháp ML × Quy tắc giao dịch (`2015–2019`)

- **Phạm vi:** chỉ miền phát triển `2015–2019` (quy tắc `0-ML` kiểm `5y 2015–2019` và `3y 2017–2019`; ML walk-forward theo quý có purge `2017–2019`).
- **Bảo mật dữ liệu:** **0** lần đọc OOS `2020–2024`, **0** lần đọc holdout `2025+`, **0** ghi vào `research/trials.jsonl`, chi phí dữ liệu `\$0`.
- **Kiểm định kỹ thuật:**
  - 100% khớp lệnh qua [`fill.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/fill.py) trên **tick bid/ask thật** (mô phỏng riêng `side=+1` và `side=-1`, **không bao giờ đảo dấu return ròng**).
  - Toàn bộ nhánh `M1–M3` đều `assert rollovers(entry_ms, exit_ms) == 0`.
  - Parity nhãn `tick_path_labels_{S1,S2}_2015_2019.parquet` khớp **bit-for-bit** với cache cũ:
    - `S1`: `matched=2.405/2.409 | med|diff|=0,00e+00 | p99=0,00e+00 | max=0,00e+00 R`.
    - `S2`: `matched=1.325/1.328 | med|diff|=0,00e+00 | p99=0,00e+00 | max=0,00e+00 R`.
  - `pytest -q`: **`60/60` pass**.
- **Scripts:** [`explore_zeroswap_tick_sleeves_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_zeroswap_tick_sleeves_2015_2019.py) · [`explore_rules_labels_ml_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_rules_labels_ml_2015_2019.py).

---

## 1. Phần B — 3 nhóm nhánh `0-swap` mới trên tick thật (`2015–2019`)

### Đã loại sạch sau phí thật
- **`M1` (WMR London 16:00 fix):** **12/12 cấu hình âm** (`sh5 = -0,03..-2,63`; tệ nhất `XAUUSD -2,63, 0/5+`).
- **`M3` (Gold LBMA PM fix & COMEX session):** **6/6 cấu hình âm** (`sh5/sh3 = -0,52..-0,87`, cả `0-ML` lẫn `RankIC`/`Ridge`).

### Nhánh `M2` (sự kiện vĩ mô nội ngày, `0` ML, `0` swap) — nhất quán về mặt cơ chế
Quy luật rõ ràng trên tick thật: **tin tuyên bố lãi suất `ECB` (`07:45 NY`) tiếp diễn** trước buổi họp báo, còn **mọi cú sốc họp báo / số liệu (`ECB presser`, `NFP`, `BoJ spike`, `FOMC presser`) đều hồi quy (`FADE`)** sau 5 phút đầu:

| Nhánh (`0` swap, `assert n_nights==0`) | Mã | `n` (5y) | `mean_bps` (`med`) | `win%` | `sh5` | `p5` | `năm+` | `[15, 16, 17, 18, 19]` | `nT3_5y` | `sh3` (`p3`) | Trạng thái |
|---|---|---:|---|---:|---:|---:|---:|---|---:|---|---|
| **`M2a_ECB_STMT_EU_30M_CONT`** | `EURUSD` | 39 | **`+2,86`** (`+0,23`) | 51,3% | **`+0,81`** | **`0,028`** | **`5/5`** | `[+0,90,+0,01,+0,36,+1,15,+1,26]` | `+0,36` | `+0,99` (`0,063`) | **PASS** |
| **`M2b_NFP_EU_30M_FADE`** | `EURUSD` | 59 | **`+7,07`** (`+5,31`) | **62,7%** | **`+1,03`** | **`0,017`** | **`5/5`** | `[+0,52,+1,93,+1,08,+0,22,+0,79]` | **`+0,70`** | `+0,72` (`0,121`) | **PASS** |
| **`M2b_NFP_EU_60M_FADE`** | `EURUSD` | 59 | **`+5,82`** (`+5,99`) | 57,6% | **`+0,85`** | **`0,034`** | `4/5` | `[-0,63,+1,22,+1,43,+0,74,+0,89]` | `+0,47` | **`+1,03`** (`0,037`) | **PASS** (`corr=0,85` với `30M`) |
| `M2a_ECB_PRESS_EU_60M_FADE` | `EURUSD` | 39 | `+11,40` (`+20,48`) | 59,0% | `+0,75` | `0,053` | `4/5` | `[+0,25,+1,43,-0,31,+1,21,+0,66]` | `+0,37` | `+0,58` (`0,154`) | Cận ngưỡng |
| `M2c_BOJ_SPK_60M_FADE` | `USDJPY` | 39 | `+13,10` (`+1,20`) | 56,4% | `+0,73` | `0,063` | `4/5` | `[-0,71,+1,58,+0,60,+1,68,+0,67]` | `+0,16` | `+0,78` (`0,114`) | Cận ngưỡng |
| `M2d_FOMC_PR_US_FADE` | `US_IDX` | 71 | `+11,51` (`+13,34`) | 63,4% | `+0,32` | `0,231` | `4/5` | `[-0,73,+0,18,+1,52,+0,68,+0,35]` | `-0,20` | `+0,56` (`0,177`) | Yếu |

*(Lưu ý về đơn vị `R`: các lệnh vĩ mô `30–60m` dùng `R = sigma_1d * sqrt(H/1440)` vốn nhỏ hơn độ biến động thật phút ra tin, nên `std_active = 2,03` (`ECB30`) và `2,72` (`NFP30`). Sharpe, `p`, `win%` và `mean_bps` không bị ảnh hưởng bởi cách chuẩn hoá này.)*

---

## 2. Block A — Thiết kế nhãn khác (đánh giá apples-to-apples trên cùng PnL `B80` tick thật)

| Nhãn × Model | `S1` `IC` (`gap`) | `S1` `sh (0×/1×/2×)` | `S1` `nT3` | `S2` `IC` (`gap`) | `S2` `sh (0×/1×/2×)` | `S2` `nT3` |
|---|---|---|---:|---|---|---:|
| `Y_RAW \| RankIC` (nền) | `+0,0657` (`+0,06`) | `+0,72/+0,52/+0,32` | `+0,39` | `+0,1533` (`+0,20`) | `+1,10/+1,01/+0,91` | `+0,70` |
| `Y_RAW \| MLP_RG` (nền) | `+0,0508` (`+0,37`) | `+0,90/+0,72/+0,53` | `+0,58` | `+0,0489` (`+0,79`) | `-0,12/-0,18/-0,24` | `-0,76` |
| **`Y_PATH_SHARPE \| MLP_RG`** | **`+0,0603`** (`+0,38`) | **`+0,93/+0,74/+0,55`** | **`+0,62`** | `+0,0642` (`+0,78`) | `-0,21/-0,29/-0,36` | `-0,81` |
| **`Y_PATH_SHARPE \| RankIC`** | `+0,0635` (`+0,06`) | `+0,25/+0,05/-0,15` | `-0,09` | **`+0,1514`** (`+0,20`) | **`+1,09/+0,99/+0,90`** (`3/3+`) | `+0,68` |
| **`Y_WINSOR_GAUSS \| Ridge`** | `+0,0293` (`+0,13`) | **`+0,79/+0,61/+0,42`** | `+0,43` | `+0,1542` (`+0,24`) | `+0,54/+0,45/+0,35` | `+0,11` |
| **`Y_WINSOR_GAUSS \| RankIC`** | `+0,0658` (`+0,06`) | `+0,72/+0,52/+0,32` | `+0,39` | **`+0,1531`** (`+0,20`) | **`+1,09/+0,99/+0,90`** (`p=0,031`) | `+0,68` |
| `Y_NET_BINARY \| Ridge/MLP` | `+0,032..+0,058` | `-0,34..+0,07` | `-0,74..-0,25` | `+0,042..+0,095` | `-0,32..+0,06` | `-0,84..-0,40` |
| `Y_NET_TERNARY` | `+0,022..+0,044` | `+0,18..+0,36` | `-0,13..+0,02` | `+0,073..+0,124` | `+0,27..+0,86` | `-0,31..+0,34` |
| `Y_TRIPLE_BARRIER` (nhãn) | `+0,029..+0,052` | `-0,15..+0,46` | `-0,45..+0,19` | `+0,008..+0,142` | `-0,01..+0,91` | `-0,84..+0,42` |

- **Kết luận nhãn:** **Nhãn liên tục đã xử lý nhiễu/đường đi (`Y_PATH_SHARPE`, `Y_WINSOR_GAUSS`) tốt hơn rõ rệt** việc rời rạc hóa thành binary/ternary/barrier (vứt bỏ thông tin độ lớn làm sụp cả `S1` lẫn `S2`).

---

## 3. Block B — Phương pháp ML khác (`2017–2019`)

| Model | `S1` `IC` (`gap`) | `S1` `sh (0×/1×/2×)` | `S1` `yr [17,18,19]` | `S2` `IC` (`gap`) | `S2` `sh (0×/1×/2×)` | `S2` `yr [17,18,19]` |
|---|---|---|---|---|---|---|
| `RankIC` | `+0,0657` (`+0,06`) | `+0,72/+0,52/+0,32` | `[+0,55,+0,23,+1,36]` | `+0,1533` (`+0,20`) | `+1,10/+1,01/+0,91` | `[+1,03,+1,92,-0,22]` |
| `MLP_RG` | `+0,0508` (`+0,37`) | **`+0,90/+0,72/+0,53`** | `[+1,01,+0,62,+1,07]` | `+0,0489` (`+0,79`) | `-0,12/-0,18/-0,24` | `[+0,38,-0,42,+0,02]` |
| **`PLS_1`** | `+0,0235` (`+0,13`) | `+0,37/+0,18/-0,02` | `[+0,17,+0,66,+0,22]` | **`+0,1366`** (`+0,18`) | **`+1,09/+1,01/+0,93`** (`p=0,033`) | **`[+1,15,+1,15,+1,34]`** |
| `PLS_2` | `+0,0397` (`+0,12`) | `+0,60/+0,40/+0,20` | `[+0,51,+0,52,+0,75]` | `+0,1559` (`+0,24`) | `+0,69/+0,60/+0,51` | `[+1,58,+0,29,+1,09]` |
| `Huber_L2` | `+0,0290` (`+0,15`) | `+0,52/+0,33/+0,14` | `[-0,16,+0,56,+1,31]` | `+0,1084` (`+0,32`) | `+0,22/+0,14/+0,05` | `[+1,29,+0,40,-0,69]` |
| `Logistic_L2` | `+0,0321` (`+0,10`) | `+0,07/-0,15/-0,36` | `[+0,11,-0,44,+0,49]` | `+0,0945` (`+0,29`) | `+0,06/-0,04/-0,13` | `[+0,77,+0,23,-0,59]` |
| `MetaLabel` | `+0,0353` | `+0,06/-0,18/-0,43` | `[+0,70,-0,49,+0,08]` | `+0,0697` | `+0,28/+0,20/+0,12` | `[+1,20,+0,26,-0,03]` |
| `Ens5_Diverse` | `+0,0476` | `+0,79/+0,61/+0,42` | `[-0,41,+0,56,+2,33]` | `+0,1215` | `+0,51/+0,42/+0,33` | `[+1,63,+0,30,+0,22]` |

- **Điểm sáng mới:** **`S2 | PLS_1`** (`1`-component Partial Least Squares — đơn giản, `gap=+0,18 < RankIC +0,20`, ổn định tuyệt đối **3/3 năm `[+1,15, +1,15, +1,34]`**!). Các phương pháp phân loại (`Logistic_L2`, `MetaLabel`) và `Ens5_Diverse` đều thua model đơn giản trên `S2`.

---

## 4. Block C — Quy tắc giao dịch khác (100% tick thật `fill.py`)

Điểm nổi bật nhất (đối chiếu với nền `R0_B80_TIME`):
- **`S1 | MLP_RG | R1_CONT_TANH`** (size liên tục theo `z` nhân quả, deadzone `|z|<0,5`): **`n=375`, `sh = +1,46 / +1,27 / +1,08` (`+0,56` Sharpe so với `R0`!), `p=0,008/0,015`, `nT3=+1,19`, `yr=[+0,44, +2,18, +1,83]`**. *(Lưu ý thẳng thắn: `R1_CONT_TANH` **không** cải thiện `RankIC` (`+0,72→+0,67`) hay `Ens5` (`+0,79→+0,59`) trên `S1`.)*
- **`S1 | MLP_RG | R5b_SWAP_ADJ`** (trừ chênh lệch swap nhân quả trước khi xếp hạng): **`+0,90/+0,72/+0,53 → +0,95/+0,84/+0,73`** (cải thiện cả `Ens5`: `+0,79/+0,61/+0,42 → +0,85/+0,68/+0,50`).
- **`S2 | PLS_1 | R3_TB_20_10`** (triple-barrier `TP=2R / SL=1R` tick thật): **`+1,09/+1,01/+0,93 → +1,45/+1,36/+1,26` (`p=0,006/0,014, nT3=+1,14, yr=[+1,06, +2,05, +1,04]`)**. Cũng cải thiện **`S2 | RankIC`** (`+1,10 → +1,18`, `nT3 +0,70→+0,87`, `3/3+`) và **`S2 | Ens5`** (`+0,51 → +0,66`).
- **`S2 | R4_LIM_015R`** (limit pullback `0,15R` trong `30m`, **tỷ lệ khớp chỉ `26–30%`**): cải thiện **cả 4/4 model** trên `S2`: `RankIC` (`+1,10→+1,47, p=0,003`), `PLS_1` (`+1,09→+1,17`), `Ens5` (`+0,51→+0,59`), `MLP_RG` (`-0,12→+0,55`). *(Trên `S1`, cửa sổ `15:55→15:58 NY` chỉ 3 phút nên `fill_rate=0%` — không dùng.)*
- **Kém/thất bại:** `S1` bỏ cuối tuần `R5a_NO_WKND` làm giảm Sharpe; `S2` `MetaLabel` sizing (`+0,08..+0,41`) sụp so với `RankIC` nền.

---

## 5. Block D — Ghép danh mục 5 nhánh **đã khử trùng lặp NFP** (`2017–2019`, 100% tick thật!)

Chỉ giữ **1** thoát lệnh NFP (`M2b_NFP_EU_30M_FADE`), tuyệt đối không cộng trùng `30M` + `60M`. Tương quan cặp giữa 5 nhánh đều **`-0,11` đến `+0,13`**.

| Danh mục 5 nhánh (`S1 + S2 + N4_POST + ECB30 + NFP30`) | Cách ghép | `sh 0×` | `sh 1×` | `sh 2×` | `noT3 (0×)` | `yr [17, 18, 19] (0×)` | `p_sign (0×/1×/2×)` | `blkShuf100 p_emp (0×/1×/2×)` |
|---|---|---:|---:|---:|---:|---|---|---|
| `PORT_BENCH_6` (3 nhánh cũ) | `InvVol120d` | `+1,70` | `+1,55` | `+1,39` | `+1,44` | `[+1,83,+1,88,+1,40]` | `0,004/0,005/0,011` | `0,0099/0,0198/0,0198` |
| **`CLEAN_5_BASE`** (`MLP R0 + RIC R0`) | `EW` | `+1,86` | `+1,71` | `+1,57` | `+1,65` | `[+1,96,+2,15,+1,43]` | `0,001/0,002/0,004` | `0,0099/0,0099/0,0099` |
| **`CLEAN_5_BASE`** (`MLP R0 + RIC R0`) | `InvVol120d` | `+1,84` | `+1,73` | `+1,62` | `+1,53` | `[+1,73,+1,91,+1,88]` | `0,002/0,003/0,003` | `0,0099/0,0099/0,0099` |
| **`CLEAN_5_PLS1`** (`MLP R0 + PLS_1 R0`) | `InvVol120d` | **`+1,91`** | **`+1,81`** | **`+1,71`** | `+1,62` | `[+1,87,+1,52,+2,44]` | **`0,001/0,001/0,001`** | **`0,0099/0,0099/0,0099`** |
| **`CLEAN_5_SWAP_TB`** (`MLP SW + RIC TB2010`) | `EW` | **`+2,03`** | **`+1,90`** | `+1,78` | **`+1,79`** | `[+1,75,+2,51,+1,74]` | `0,002/0,002/0,002` | **`0,0099/0,0099/0,0099`** |
| **`CLEAN_5_TANH`** (`MLP TANH + RIC R0`) | `InvVol120d` | **`+2,11`** | **`+2,00`** | **`+1,88`** | **`+1,86`** | `[+1,70,+2,46,+2,10]` | **`0,001/0,001/0,001`** | **`0,0099/0,0099/0,0099`** |
| `CLEAN_5_TANH_LIM` (`MLP TANH + RIC LIM015`, *28% fill*) | `EW` | `+2,50` | `+2,35` | `+2,21` | `+2,28` | `[+1,95,+3,27,+2,20]` | `0,001/0,001/0,001` | `0,0099/0,0099/0,0099` |

## 6. Đánh giá thẳng thắn

- **Thành quả thật:** cả 5 nhánh đều chạy trên **tick thật `fill.py`**, parity `0,00e+00 R`, `3/5` nhánh **0 rollover / 0 swap** (`N4_POST`, `ECB30`, `NFP30`), tương quan chéo gần `0`, chịu tốt cả `swap 2×`, và **`CLEAN_5_BASE` (không đụng quy tắc/nhãn mới)** đã tăng vọt từ `+1,70` lên **`+1,84..+1,86`** (`blkShuf100 p_emp = 0,0099`). Khi thêm nâng cấp nhẹ (`PLS_1`, `SWAP_ADJ`, `TB_20_10`, `TANH`), danh mục đạt **`+1,91..+2,11` (`0×`) / `+1,81..+2,00` (`1×`)**.
- **Cảnh báo rủi ro (tránh tự lừa mình):**
  1. **Selection bias sau nhiều vòng thăm dò `2015–2019`:** `TANH` chỉ giúp `S1 MLP_RG` mà không giúp `S1 RankIC`; do đó **`CLEAN_5_BASE` / `CLEAN_5_PLS1` đáng tin hơn `CLEAN_5_TANH_LIM`**.
  2. **Tỷ lệ khớp limit `28%`** trên `S2 | R4_LIM_015R` có thể nhạy với độ trễ / chọn lọc bất lợi khi live.
  3. **Mọi cải tiến tiếp theo trên `2015–2019` đều giảm biên lợi ích và tăng nguy cơ overfit** — bước trung thực nhất lúc này là **đóng băng 2–3 ứng viên (`CLEAN_5_BASE`, `CLEAN_5_PLS1`, `CLEAN_5_SWAP_TB`) và mở OOS `2020–2024` (`T00003+`)** để xem có sống qua COVID và chu kỳ tăng lãi suất Mỹ hay không.
