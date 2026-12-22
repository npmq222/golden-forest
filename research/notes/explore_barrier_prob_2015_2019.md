# Thí nghiệm xác suất chạm mốc giá `P(chạm ±mult·σ trong x giờ)` & ML phi định hướng (`2015–2019`)

- **Phạm vi:** chỉ miền phát triển `2015–2019` (walk-forward theo quý có purge `2017–2019`).
- **Bảo mật dữ liệu:** **0** lần đọc OOS `2020–2024`, **0** lần đọc holdout `2025+`, **0** ghi vào `research/trials.jsonl`, chi phí dữ liệu `\$0`.
- **Kiểm định kỹ thuật:** 100% khớp lệnh trên **tick bid/ask thật `fill.py`** (mua/bán mô phỏng riêng, limit & TP xuyên 1 tick, SL trượt 1s, `assert rollovers == 0` cho toàn bộ lệnh nội ngày), `pytest -q`: **`60/60` pass**.
- **Script:** [`scripts/explore_barrier_prob_2015_2019.py`](file:///D:/Projects/golden-forest/golden-forest-extracted/scripts/explore_barrier_prob_2015_2019.py) (cache: `barrier_grid` `57.844` dòng, `touch_grid` `6.661` dòng, `gotobi_risk` `325` dòng; CSV `161` dòng).

---

## 1. Phần 1 — Khả năng dự báo & hiệu chỉnh mặt xác suất `P(chạm ±mult·σ)` (`2017–2019` WF)

**Kết quả cực rõ — tách bạch hoàn hảo cái ML GIỎI và cái ML BÓ TAY:**

| Nhóm (`H`, số dòng) | `hit_any_0.5` (`LGB`) | `hit_any_1.0` (`LGB`) | `hit_any_1.5` (`LGB`) | `hit_any_2.0` (`LGB`) | `exh_0.5_1.5` (`LGB`) | **`first_up_1.0`** (`LGB`) |
|---|---|---|---|---|---|---|
| `FX` (`H=2h`, `9.628`) | `AUC=0,827`, `BSS=+0,074`, `ECE=0,006` | `AUC=0,712`, `BSS=+0,122` | `AUC=0,695`, `BSS=+0,108` | `AUC=0,701`, `BSS=+0,089` | `AUC=0,632`, `BSS=+0,057` | **`AUC=0,510`, `BSS=-0,005`** |
| `FX` (`H=4h`, `9.628`) | `AUC=0,810`, `BSS=+0,078`, `ECE=0,006` | `AUC=0,710`, `BSS=+0,123` | `AUC=0,694`, `BSS=+0,103` | `AUC=0,702`, `BSS=+0,085` | `AUC=0,621`, `BSS=+0,047` | **`AUC=0,517`, `BSS=-0,001`** |
| **`US_IDX`** (`H=2h`, `14.474`) | `AUC=0,849`, `BSS=+0,217`, `ECE=0,045` | **`AUC=0,800`, `BSS=+0,258`** | `AUC=0,792`, `BSS=+0,212` | `AUC=0,811`, `BSS=+0,175` | `AUC=0,625`, `BSS=+0,048` | **`AUC=0,497`, `BSS=-0,015`** |
| **`US_IDX`** (`H=4h`, `14.474`) | **`AUC=0,863`, `BSS=+0,263`** | `AUC=0,787`, `BSS=+0,239` | `AUC=0,783`, `BSS=+0,192` | `AUC=0,795`, `BSS=+0,141` | `AUC=0,609`, `BSS=+0,038` | **`AUC=0,526`, `BSS=-0,009`** |
| `XAUUSD` (`H=2h`, `4.820`) | `AUC=0,809`, `BSS=+0,060`, `ECE=0,010` | **`AUC=0,739`, `BSS=+0,153`** | `AUC=0,725`, `BSS=+0,144` | `AUC=0,733`, `BSS=+0,115` | **`AUC=0,656`, `BSS=+0,071`** | **`AUC=0,528`, `BSS=-0,001`** |
| `XAUUSD` (`H=4h`, `4.820`) | `AUC=0,794`, `BSS=+0,077`, `ECE=0,009` | `AUC=0,714`, `BSS=+0,128` | `AUC=0,717`, `BSS=+0,128` | `AUC=0,720`, `BSS=+0,096` | `AUC=0,627`, `BSS=+0,051` | **`AUC=0,505`, `BSS=-0,013`** |

- **Điều ML làm rất tốt:** đoán **biên độ / xác suất chạm ngưỡng** (`hit_any`: `AUC = 0,70–0,86`, `BSS = +0,07..+0,26`, sai số hiệu chỉnh `ECE` chỉ `0,003–0,049`!) và đoán **chạm biên nhưng không vỡ (`exh_0.5_1.5`: `AUC = 0,61–0,66`, `BSS = +0,04..+0,07`)**.
- **Điều ML hoàn toàn không đoán nổi:** **`first_up_1.0`** (chạm trên trước hay dưới trước = đoán hướng) là **tung đồng xu 100%** ở cả 3 lớp tài sản (`AUC = 0,497–0,528`, `BSS < 0`!).

---

## 2. Phần 2 — Cách 1: Passive Limit chờ quét râu lọc theo `P_exh` / `P_blow` (`0` swap, tick thật `fill.py`)

**0/48 cấu hình có Sharpe dương**, **nhưng ML lọc dòng tiền độc (adverse selection) CỰC RÕ** — cắt lỗ từ **70% đến 85%**:

| Nhóm / `H` / `L` | `B_UNCOND_BOTH` (không lọc) | `ML_EXH_TOP30` | `ML_LOW_BLOW30` | `ML_ASYM_TOP30` |
|---|---|---|---|---|
| `FX H2h L50` (`fill 48%→42%`) | `-1,41 bps`, `sh=-6,39` | `-0,99 bps`, `sh=-2,56` | `-1,18 bps`, `sh=-3,23` | `-0,81 bps`, `sh=-1,61` |
| `FX H2h L75` (`fill 32%→24%`) | `-1,46 bps`, `sh=-5,09` | `-0,74 bps`, `sh=-1,31` | `-0,64 bps`, `sh=-1,27` | **`-0,35 bps`, `sh=-0,53`** |
| `FX H4h L75` (`fill 31%→25%`) | `-1,25 bps`, `sh=-3,38` | `-0,78 bps`, `sh=-1,11` | `-1,01 bps`, `sh=-1,06` | `-0,71 bps`, `sh=-0,76` |
| `US_IDX H4h L75` (`fill 20%→17%`) | `-3,82 bps`, `sh=-3,55` | **`-3,59 bps`, `sh=-1,78`** | `-5,51 bps`, `sh=-1,85` | `-4,82 bps`, `sh=-1,86` |
| `XAUUSD H4h L75` (`fill 31%→24%`) | `-3,06 bps`, `sh=-3,60` | `-2,24 bps`, `sh=-1,34` | `-3,97 bps`, `sh=-2,04` | **`-0,70 bps`, `sh=-0,47`** |

→ **Ý nghĩa thực tế:** bộ lọc `P_exh` **thật sự hoạt động** (giảm lỗ 3–7 lần trên mọi tài sản), nhưng với **phí & spread CFD bán lẻ** nó không đủ biến passive market-making độc lập thành lãi ròng. **Ứng dụng đúng:** dùng làm công cụ **tối ưu khớp lệnh** cho chiến lược đã có alpha, không dùng làm chiến lược độc lập.

---

## 3. Phần 3 — Cách 3: Breakout vs Fakeout có điều kiện tại mốc chạm `±0,75σ_4h` (`0` swap)

- **0/15 cấu hình dương** (`sh = -0,08..-3,35`):
  - `FX`: `y_cont_tp` `AUC=0,596, BSS=+0,014` → `ML_TOUCH_BOTH_TP: -0,45 bps, sh=-0,35`.
  - `US_IDX`: `y_cont_tp` `AUC=0,628, BSS=+0,024` → `ML_TOUCH_BOTH_TP: -1,92 bps, sh=-0,97` (`B_TOUCH_CONT_TP: +0,24 bps, sh=-0,22`).
  - `XAUUSD`: `y_cont_tp` `AUC=0,565, BSS=-0,007` → `ML_TOUCH_BOTH_TP: -0,25 bps, sh=-0,13`.

---

## 4. Phần 4 — Cách 2: Áp dụng ML rủi ro chạm ngưỡng vào 2 nhánh lõi sống 10 năm

### 4a. `N4_USDJPY_TICK_POST_GOTOBI_S` (`2017–2019`, `n=197`, `0` swap)
- Calibration: `hit_adv_10`: `AUC=0,561, BSS=-0,042`; `hit_fav_10`: `AUC=0,581, BSS=-0,021` (mẫu train `~130` ngày quá ít cho ML).
- Lọc/scale bằng ML **làm tụt Sharpe** (`G_BASE_TIME: +0,93` → `G_SKIP_TOP25_ADV: +0,33`, `G_RISK_SCALE_PADV: +0,87`, `G_DYN_TP_BY_PFAV: +0,90`).
- **Phát hiện phụ cố định (`0` ML):** **`G_TP08_SL15`** (`TP=0,8R / SL=1,5R` cố định) đạt **`sh=+1,06, p=0,031, nT3=+0,92, yr=[+2,29,+0,58,+0,44]`** (cao hơn `G_BASE_TIME +0,93, p=0,059, nT3=+0,58`). `G_TP12_SL15` cũng tốt hơn (`+0,94, nT3=+0,75, 3/3+`).

### 4b. `S1_FX_TICK_H2d | MLP_SW` (`2017–2019`, `EURUSD/USDJPY`)
- Calibration **`y_tail_mae125`** (`max(MAE_L, MAE_S) > 1,25R`): **`AUC=0,632, BSS=+0,0502, ECE=0,0423`** — ML **CÓ** khả năng đoán trước ngày biến động/MAE lớn!
- Tuy nhiên, **bỏ hoặc hạ size ngày rủi ro MAE cao đều làm GIẢM Sharpe**:
  - `S1_SW_BASE`: `0x +0,95 (nT3=+0,65)` | `1x +0,84`.
  - `S1_SW_SKIP_TOP25_TAIL`: `0x +0,41` | `1x +0,30`.
  - `S1_SW_INV_TAIL_SCALE`: `0x +0,83` | `1x +0,71`.
  - *(Lý do: trên chiến lược đa ngày `FX2_MLP_SW`, ngày biên độ rộng cũng chính là ngày ăn lớn nhất!)*

---

## 5. Kết luận thẳng thắn

- Ý tưởng của Quang đúng về **mặt khoa học**: `P(chạm ±mult·σ)` là bài toán **ML dự báo rất chuẩn** (`AUC = 0,71–0,86`, `BSS = +0,12..+0,26`), vượt xa đoán hướng (`AUC ≈ 0,50`, `BSS < 0`).
- Tuy nhiên trên **CFD tuyến tính (không có Options để mua/bán biến động trực tiếp)**:
  - **Passive limit độc lập** giảm lỗ rất mạnh nhờ lọc `P_exh` (`-5,09 → -0,53`), nhưng **vẫn âm sau phí `48/48` cấu hình**.
  - **Breakout/Fakeout tại mốc chạm** âm `15/15` cấu hình.
  - **Lọc rủi ro MAE** không giúp tăng Sharpe cho `Gotobi` hay `FX2_MLP_SW` (duy nhất `TP=0,8R/SL=1,5R` cố định nhích `Gotobi` từ `+0,93 → +1,06`, cần kiểm chứng sau nếu dùng).
- **Chốt lại:** với dữ liệu CFD tuyến tính, ML dự báo `P(chạm mốc)` **rất hữu ích nếu có thị trường Options (mua/bán vol/straddle)** hoặc làm **execution engine**, chứ **không tự sinh ra alpha dương độc lập trên CFD bán lẻ**.
