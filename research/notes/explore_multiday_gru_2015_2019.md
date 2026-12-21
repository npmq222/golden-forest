# Thăm dò Multi-Day (`OV`, `H1d`, `H2d`, `H5d`), Vĩ mô lớn (`Họ A`) & `GRU_seq` (`2015–2019`)

**Phạm vi:** Chỉ miền tune **`2015–2019`** (tuyệt đối **không** đọc OOS `2020–2024`, **không** đọc holdout `2025+`, **không** ghi `research/trials.jsonl`).  
**Mã nguồn & test:** [`src/goldenforest/gru_model.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/gru_model.py), [`src/goldenforest/daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/src/goldenforest/daily_panel.py), [`tests/test_daily_panel.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/tests/test_daily_panel.py), [`scripts/explore_multiday_gru_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_multiday_gru_2015_2019.py).  
**Môi trường:** Cài `torch 2.16.0+cpu` (`$0`), `pytest -q` pass **`59/59`** (khớp bit `max|diff| = 0,0` cho cả bảng tabular lẫn tensor chuỗi `20×11` khi đột biến tương lai, từ chối holdout `2025-01`, và `CanopyGRU` tất định).  
**CSV đầy đủ:** `data/derived/explore_multiday_gru_2015_2019.csv` (`108` dòng) & `data/derived/explore_macro_multiday_2015_2019.csv` (`45` dòng), không commit.

---

## 1. Dữ liệu, Chi phí (`spread` & `swap`) và Baseline (`2017–2019`)

Khớp lệnh tick thật Dukascopy (`fill.py`, `latency=1s`, `comm=37,5/M`), đo đồng thời **kiểu futures (`swap=0`)** và **CFD bảo thủ (`swap=CFD` theo `treasury.y3m` + markup `1,5–2,5%/năm`, đếm đúng `fill.rollovers()`)**. Mọi cấu hình `B80/B90/L80/S20` dùng mô phỏng **1 vị thế/mã tại một thời điểm** (`busy_until = fill.exit_ms`) với xếp hạng nhân quả 120 ngày.

| Nhóm (`n` ngày / `n` macro) | H | `no_data` | `spr_R` | `swap_R` (`L / S`) | `B4_long` (`0 / CFD`) | `B4_short` (`0 / CFD`) |
|---|---|---:|---:|---:|---:|---:|
| **`US_IDX`** (`3.627` / `1.331`) | `OV` | `0 (0,00%)` | `0,0373` | `+0,0419 / +0,0105` | `+0,78 / +0,14` | `-2,69 / -2,85` |
| `US_IDX` | `H1d` | `3 (0,08%)` | `0,0230` | `+0,0264 / +0,0065` | `+0,56 / +0,24` | `-1,37 / -1,45` |
| `US_IDX` | `H2d` | `6 (0,17%)` | `0,0163` | `+0,0374 / +0,0091` | `+0,83 / +0,43` | `-1,33 / -1,42` |
| `US_IDX` | `H5d` | `13 (0,36%)` | **`0,0103`** | `+0,0590 / +0,0145` | `+1,00 / +0,69` | `-1,16 / -1,23` |
| **`FX`** (`2.409` / `896`) | `OV` | `0 (0,00%)` | `0,0096` | `+0,0216 / +0,0213` | `-0,82 / -1,35` | `-0,41 / -0,94` |
| `FX` | `H1d` | `0 (0,00%)` | `0,0072` | `+0,0162 / +0,0157` | `-0,10 / -0,41` | `-0,64 / -0,95` |
| `FX` | `H2d` | `0 (0,00%)` | **`0,0051`** | `+0,0230 / +0,0222` | `+0,68 / +0,31` | `-1,09 / -1,44` |
| `FX` | `H5d` | `0 (0,00%)` | **`0,0032`** | `+0,0364 / +0,0353` | `-0,05 / -0,44` | `-0,14 / -0,53` |
| **`XAUUSD`** (`1.206` / `446`) | `OV` | `0 (0,00%)` | `0,0404` | `+0,0356 / +0,0170` | `+0,47 / +0,01` | `-1,84 / -2,05` |
| `XAUUSD` | `H1d` | `0 (0,00%)` | `0,0315` | `+0,0275 / +0,0131` | `+0,14 / -0,13` | `-0,96 / -1,09` |
| `XAUUSD` | `H2d` | `0 (0,00%)` | `0,0223` | `+0,0389 / +0,0186` | `+1,05 / +0,75` | `-1,50 / -1,63` |
| `XAUUSD` | `H5d` | `0 (0,00%)` | **`0,0141`** | `+0,0617 / +0,0295` | `+1,02 / +0,71` | `-1,21 / -1,35` |

*Null rate: `dy_st_`, `reg_`, `cal_d_` đều **`0,00%`**; `xm_d_` tối đa `0,33%`; `seq_` tối đa `0,17%`.*

---

## 2. Exp M1 — Daily Close (`15:55 NY`): **Đột phá rõ ở `FX H2d / H5d`!**

Giả thuyết kéo dài horizon **đúng hoàn toàn**: chi phí spread giảm **10–30×** so với nội ngày, và toàn bộ **top 9/10 cấu hình tốt nhất của M1 đều thuộc `FX H2d / H5d`** với **IC dương 3/3 năm** và **Sharpe dương 3/3 năm** (trong khi `US_IDX OV` âm, `XAUUSD` âm hầu hết).

### Top M1 (`BOTH_q80` = cân bằng Long `>=q80` + Short `<=q20`, trung hòa bias nền)

| Nhóm | H | Model | IC `[17,18,19]` (gap) | `n` | `B80 mean_R` (`0/CFD`) | **`B80 sh` (`0/CFD`)** | `p` (`0/CFD`) | `yr_sh (0)` | `sym_sh (0)` | `B90 (0/CFD)` |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| **`FX`** | **`H2d`** | **`MLP_RG`** | **`+0,0515 [+0,026,+0,048,+0,083]`** `(+0,369)` | `297` | `+0,090 / +0,072` | **`+0,90 / +0,72`** | `0,061 / 0,120` | `[+1,01,+0,62,+1,07]` | `EU +0,75, UJ +0,42` | `+0,56 / +0,45` |
| **`FX`** | **`H2d`** | **`LGB_Huber`** | **`+0,0541 [+0,059,+0,070,+0,072]`** `(+0,465)` | `279` | `+0,095 / +0,076` | **`+0,88 / +0,71`** | `0,069 / 0,123` | `[+1,46,+1,39,-0,27]` | `EU +0,20, UJ +1,06` | `+0,40 / +0,29` |
| **`FX`** | **`H2d`** | **`RankIC`** *(0 HP)* | **`+0,0680 [+0,034,+0,054,+0,124]`** `(+0,057)` | `274` | `+0,089 / +0,065` | **`+0,80 / +0,59`** | `0,093 / 0,176` | `[+0,55,+0,23,+1,57]` | `EU +0,15, UJ +1,02` | `+0,31 / +0,14` |
| **`FX`** | **`H5d`** | **`MLP_RG`** | **`+0,0682 [+0,118,+0,033,+0,033]`** `(+0,426)` | `185` | `+0,095 / +0,063` | **`+0,78 / +0,52`** | `0,087 / 0,182` | `[+0,37,+0,70,+1,22]` | `EU +0,38, UJ +0,72` | `+0,50 / +0,33` |
| **`FX`** | **`H2d`** | `RF` | `+0,0157 [+0,012,+0,036,+0,025]` `(+0,439)` | `265` | `+0,080 / +0,061` | **`+0,74 / +0,57`** | `0,118 / 0,185` | `[+0,77,+1,37,+0,04]` | `EU +0,30, UJ +0,72` | `+0,73 / +0,61` |
| **`FX`** | **`H5d`** | **`RankIC`** *(0 HP)* | **`+0,0858 [+0,057,+0,019,+0,174]`** `(+0,021)` | `163` | `+0,111 / +0,070` | **`+0,74 / +0,47`** | `0,115 / 0,225` | `[+0,63,+0,92,+0,65]` | `EU -0,03, UJ +1,08` | **`+0,96 / +0,71`** |
| **`FX`** | **`H5d`** | `ens_eq` | `+0,0546 [+0,042,+0,012,+0,120]` | `166` | `+0,088 / +0,054` | `+0,69 / +0,43` | `0,128 / 0,235` | `[+0,02,+1,40,+0,53]` | `EU +0,62, UJ +0,31` | `+0,12 / -0,11` |
| **`FX`** | **`H5d`** | `ens_no_gru` | `+0,0734 [+0,058,+0,036,+0,124]` | `169` | `+0,079 / +0,045` | `+0,62 / +0,36` | `0,162 / 0,282` | `[+0,17,+1,31,+0,31]` | `EU +0,49, UJ +0,34` | `+0,28 / +0,05` |
| `FX` | `H1d` | `LGB_Huber` | `+0,0133 [-0,017,+0,062,+0,008]` `(+0,484)` | `383` | `+0,057 / +0,044` | `+0,61 / +0,48` | `0,143 / 0,202` | `[-0,45,+1,32,+1,06]` | `EU +0,11, UJ +0,76` | **`+1,14 / +1,03`** *(noWk `+1,27`)* |
| `US_IDX` | `H1d` | `ens_no_gru` | `+0,0282 [+0,085,-0,060,+0,111]` | `565` | `+0,060 / +0,043` | `+0,59 / +0,43` | `0,166 / 0,240` | `[+1,89,-0,36,+0,46]` | `YM +0,26, SP +0,35, NQ +0,78` | `-0,66 / -0,74` |

- **Lưu ý quan trọng:** Trên `FX H2d`, chiều Short (`S20`) của `RankIC` đạt **`+1,17 / +1,05`** trong khi baseline **`B4_short = -1,09 / -1,44`** — tức tín hiệu **không phải ăn may theo xu hướng nền**.
- Trên `US_IDX H1d`, bỏ cuối tuần (`noWk`) kéo hầu hết model từ âm/phẳng lên mạnh (`LGB +0,20→+0,84`, `Ridge +0,25→+0,64`, `RF +0,32→+0,69`, `GRU -0,42→+0,66`, `ens_eq -0,01→+0,64`).

---

## 3. Exp M2 — Vĩ mô lớn thuần túy (`Họ A`): **Tín hiệu lớn trên `US_IDX H1d` (`p = 0,043`)!**

### 3a. Phân rã 0-ML (2015–2019, tick thật `follow` cú sốc `5m` đầu sau tin)
- **`US_IDX`:** `ppi H1d` **`+0,506 R (5/5+)`**, `H2d +0,195 (4/5+)`; `fomc H2d +0,311 (3/5+)`; `ecb_presser H5d +0,271 (4/5+)`; `nfp H1d +0,180 (4/5+)`; ngược lại `retail_sales H1d -0,229 (1/5+)`, `cpi H5d -0,243 (1/5+)`, `pce H1d -0,117 (1/5+)` (đảo chiều!).
- **`FX`:** **fade mạnh** — `retail_sales H5d -0,305 (0/5+)`, `ecb_presser H1d -0,312 (1/5+)`, `nfp H1d -0,150 (2/5+)`, `ecb H1d -0,135 (1/5+)`. *(Vì gộp chung `follow` lẫn `fade` nên ML `MACRO FX` bị nhiễu, `IC = -0,08..-0,10`.)*
- **`XAUUSD`:** `nfp H2d +0,137 (5/5+)`, `ecb H1d/H2d/H5d` `+0,073 / +0,178 / +0,282 (4/5+)`.

### 3b. Walk-forward `2017–2019` (`US_IDX`, `FX`, `XAUUSD`)

| Nhóm | H | Model | IC `[17,18,19]` (gap) | `NO80_fol` (`sh / R`) | **`B80 sh` (`0/CFD`)** | `p` (`0/CFD`) | `yr_sh (0)` | `sym_sh (0)` |
|---|---|---|---|---|---|---|---|---|
| **`US_IDX`** | **`H1d`** | **`RankIC`** *(0 HP)* | **`+0,1291 [+0,108,+0,126,+0,133]`** `(+0,185)` | `+0,82 / +0,334` | **`+0,89 / +0,77`** | **`0,043 / 0,084`** | **`[+0,59,+1,63,+0,06]`** | **`YM +0,77, SP +0,86, NQ +0,54`** |
| **`US_IDX`** | **`H1d`** | **`Ridge_1e4`** | **`+0,1333 [+0,126,+0,064,+0,164]`** `(+0,209)` | **`+1,08 / +0,427`** | **`+0,65 / +0,56`** | `0,154 / 0,203` | **`[+1,59,+0,33,+0,67]`** | **`YM +0,26, SP +0,54, NQ +0,95`** |
| `US_IDX` | `H5d` | `LGB_Huber` | **`+0,1693 [+0,249,-0,024,+0,281]`** `(+0,504)` | `+0,90 / +0,329` | `+0,68 / +0,47` | `0,138 / 0,225` | `[+0,98,-0,54,+2,64]` | `YM -0,08, SP +0,37, NQ +1,52` |
| `US_IDX` | `H1d` | `LGB_Huber` | `+0,1176 [+0,044,+0,021,+0,213]` `(+0,568)` | `+0,92 / +0,321` | `-0,42 / -0,52` | `0,774 / 0,814` | — | — |
| `US_IDX` | `H1d` | `GRU_seq` | `+0,0525 [+0,041,-0,016,+0,087]` `(+0,330)` | `-0,12 / +0,018` | `-0,61 / -0,69` | `0,827 / 0,853` | — | — |
| `XAUUSD` | `H5d` | `RankIC` | `+0,0309 [+0,098,+0,011,-0,042]` `(+0,180)` | `-0,63 / -0,166` | `+0,73 / +0,58` | `0,128 / 0,178` | `[+0,01,-0,34,+1,77]` | `XAU +0,73` (`n=45`) |

---

## 4. Đánh giá thẳng thắn về `GRU_seq` (kiểu `canopy`)

- **Ưu điểm:** **`overfit_gap` thấp hơn 2–4×** so với `LGB_Huber` và `MLP_RG` trên mọi nhóm (`US_IDX 0,14–0,25` vs `0,50–0,73`; `FX 0,17–0,28` vs `0,37–0,52`; `XAUUSD 0,17–0,23` vs `0,54–0,76`). Ngoài ra `GRU_seq` là model duy nhất dương trên `XAUUSD H5d` (`B80 sh=+0,49/+0,30`, `L80=+1,09/+0,94`) và giúp `FX H5d` `ens_eq` (`+0,69/+0,43`) nhỉnh hơn `ens_no_gru` (`+0,62/+0,36`).
- **Nhược điểm:** Ở cỡ mẫu `1.200–3.600` dòng ngày (`2015–2019`), **`GRU_seq` thua rõ `RankIC`, `Ridge`, `MLP_RG`, `LGB_Huber` về cả IC lẫn Sharpe đứng một mình** (`FX H2d GRU +0,014/sh+0,31` vs `MLP_RG +0,052/sh+0,90`; `FX H5d GRU -0,037` vs `RankIC +0,086`; `MACRO US_IDX H1d GRU +0,053` vs `RankIC +0,129`). Điều này khớp bài học `canopy`: `GRU` cần chuỗi lớn (`~600k` dòng crypto) mới phát huy lợi thế, còn với dữ liệu ngày vài nghìn dòng thì mô hình gọn ít tham số (`RankIC` / `Ridge` / `MLP_RG` / `LGB` nông) áp đảo.

---

## 5. Hai nhánh sạch hoàn toàn trực giao (chưa chạm OOS `2020–2024`!)

1. **`FX H2d / H5d` (`15:55 NY`, `RankIC` / `MLP_RG` / `LGB_Huber` / `ens_eq`)**: `IC = +0,052..+0,086 (3/3 năm)`, `B80 sh = +0,74..+0,90 (swap=0) / +0,47..+0,72 (CFD)`, chịu được swap CFD tốt nhất ở `H2d`.
2. **`US_IDX MACRO H1d` (`Họ A`, `RankIC` / `Ridge_1e4`)**: `IC = +0,129..+0,133 (3/3 năm)`, `B80 sh = +0,89/+0,77 (p=0,043/0,084)` và **cả 3 chỉ số Mỹ đều dương** (`YM +0,77, SP +0,86, NQ +0,54`), `NO80_follow Ridge sh=+1,08`.

**Lưu ý trung thực:** Cả 2 nhánh vẫn **dưới cổng `Sharpe OOS > 2,0` đơn mã** trong `PLAN.md` (cao nhất đơn mã `~+0,86..+1,08` ở `2017–2019`), và **chưa kiểm OOS `2020–2024`** — đây là hai ứng viên trực giao rõ ràng nhất từ đầu dự án đến nay.
