# Bản đồ các hướng ML và lộ trình (2026-12-23)

Gộp từ sáu báo cáo của subagent (Canopy, bài toán và nhãn, feature, mô hình, từ điểm số đến tiền, kiểm định) và các phép thử tôi tự chạy.
Báo cáo gốc và script: `D:\canopy_work\golden-forest\ml_map\` (ngoài repo). Chỉ dùng dữ liệu tới 2019-12-31, không chấm 2020–2024, không ghi trial.

Ký hiệu: **[K]** tôi đã kiểm hoặc tự đo; **[S]** subagent đo, tôi chưa kiểm lại; **[P]** đã có trong ghi chú dự án; **[Đ]** đánh giá, không phải số đo.

## 1. Kết luận

1. **Giới hạn chính là số quan sát độc lập, không phải mô hình.** Trên FX2, IC nhỏ nhất phát hiện được khoảng 0,05, trong khi IC thật thường 0,01–0,05 [S].
   Cài tín hiệu giả IC 0,05 vào dữ liệu: Ridge chỉ tìm lại 24%, MLP hiện tại 10% [S].
2. **Phần ML của FX2 chưa đủ tin.** Trên Dev nó thắng carry nhưng chưa vượt nhãn xáo (p 0,12–0,22); trên OOS đã báo thì thua carry (mục 3) [K, P].
3. **ML dự báo biến động tốt, dự báo hướng kém.** HAR + VIX giảm sai số phương sai 2 ngày 19–41% trên EURUSD, S&P và vàng [S], nhưng chỉ đáng khoảng
   +0,1 Sharpe khi dùng để chỉnh khối lượng, chưa khác 0 [S].
4. **Chỗ ML còn dư địa nhất là gộp nhiều loại sự kiện** để tìm và định cỡ nhánh mới, thay vì đoán hướng trên một nhánh ít lệnh [Đ].

## 2. Lỗi phải sửa trước

**Cập nhật 2026-12-23:** bốn dòng đầu đã sửa; bước 1 của lộ trình đã chạy và FX2 không thắng carry, xem [`fixes_rescore_2026-12-23.md`](fixes_rescore_2026-12-23.md).

| Lỗi | Ở đâu | Ảnh hưởng | Kiểm |
|---|---|---|---|
| Lãi suất EUR luôn bằng 0 trong swap | `daily_panel.py:692` | Bán EURUSD được ghi thừa khoảng 1,1 bp/đêm khi ECB ở 4%. Lãi FX2 OOS cao hơn khoảng 4%, tối đa khoảng 15% [S]; tác động lên việc chọn lệnh chưa biết | [K] code |
| Vàng, bạc tính phí như FX (25 thay vì 37,5 mỗi triệu mỗi chiều) | `continuous_sim.py:107`, `daily_panel.py:161` | Thiếu 0,25 bp mỗi vòng: PRE_CPI và phần vàng của PF_CORE3. `cfd_mkp` cũng dùng markup FX | [K] |
| Lệnh "2 ngày" vào ngay trước 22/12 kéo dài 14–17 đêm | `_next_valid_day` | 16–20 dòng trên Dev | [S] |
| `_block_shuffle_p` không kiểm được lợi thế | `run_trial_int1_btc_fomc_oos.py:118` | Bỏ qua `blkShuf500` của script này và `blkP` trong ghi chú `explore_multiasset_continuous_2015_2019.md` (cùng lỗi, dòng 109 của script). Bản trong `run_trial_port5_oos.py` đảo dấu nên đúng | [K] code |
| Cache FX Dev cũ hơn commit `a3dce9e` | `daily_panel_FX_2015_2019.parquet` | Một cột (DAX) lệch ở 79% số dòng | [S] |
| Chuỗi vĩ mô bản sửa sau (NFCI, STLFSI4, bất định chính sách) | `factors.py:288` | 2/37 cột của FX2, tác động chưa đo | [K] code |
| Không có cột mã, EURUSD và USDJPY ngược chiều USD | `daily_panel.py:112-155` | Sai cấu trúc; sửa chưa cho cải thiện rõ | [K] code |
| Dừng sớm của MLP kiểm trên mẫu ngẫu nhiên | `run_trial_int1_btc_fomc_oos.py:476` và các script khác | Không rò rỉ sang OOS, tác động nhỏ | [K] code |
| "Ridge_1e4" là hai mô hình (phạt 1e3 khi ít mẫu) | `audit_s1_carry_g10_2015_2024.py:214` và 4 script | So sánh Ridge Dev với OOS không hợp lệ | [K] |
| "Gộp Long/Short có IC gấp 2–3 lần" so hai mục tiêu khác nhau | `bench_models_sampling_2015_2019.py:583` | Rút lại kết luận này | [K] |
| Hai định nghĩa Gotobi, không xét ngày nghỉ Nhật | `features.py:1393`, `run_trial_port5_oos.py:209` | Nhỏ | [S] |

## 3. Các phép thử tôi tự chạy

**FX2: ML có thêm gì cho carry?** Dev 2017–2019, swap đã sửa, hai bộ 20 seed không trùng nhau.

| Điểm số | Sharpe, seed 0–19 | Sharpe, seed 20–39 |
|---|---|---|
| Chỉ carry | -1,09 | -1,09 |
| Carry + 0,5 × ML | +0,22 | +0,96 |
| Carry + ML | +1,03 | +0,54 |
| Carry + 2 × ML | +1,20 | +0,79 |
| Chỉ ML | +1,42 | +1,00 |

IC gộp 40 seed `+0,049`, khoảng 90% `[0,004; 0,097]`. Bỏ 5 ngày tốt nhất, Sharpe của carry + ML còn `+0,43`. Trên OOS đã báo: carry `+1,53`, riêng MLP `+0,19` [P].
Học từ 2012 thay vì 2015 thì IC còn `+0,013` [S].

**FX2 so với nhãn dịch thời gian:** 40 lần dịch nhãn, mỗi lần 10 seed: IC ngẫu nhiên có độ lệch chuẩn `0,039`, mốc 95% là `+0,078`.
IC thật của bốn bộ 10 seed không trùng nhau: `+0,046`, `+0,053`, `+0,028`, `+0,049` (p `0,12–0,22`). **MLP của FX2 chưa vượt được mức ngẫu nhiên trên Dev.**
Khoảng `[0,004; 0,097]` ở trên lấy từ bootstrap theo tuần nên hẹp hơn thực tế; lấy phép thử dịch nhãn làm chuẩn.

**Mục tiêu nhiều kỳ hạn (1, 2, 5 ngày) trên dữ liệu không dùng để tìm ra nó:** luật dừng đặt trước là đóng nếu IC của MLP (10 seed) không tăng ở
một trong hai bộ, hoặc tăng trung bình dưới `+0,01`.

| Bộ dữ liệu | IC nhãn 2 ngày | IC nhiều kỳ hạn | Chênh (khoảng 90%) | Số seed tốt hơn |
|---|---|---|---|---|
| 8 cặp G10 khác, 2017–2019 | +0,033 | +0,025 | -0,008 [-0,022; +0,006] | 2/10 |
| FX2, 2014–2016 | +0,013 | +0,030 | +0,017 [+0,002; +0,034] | 5/10 |

RankIC cũng không tăng ở cả hai bộ (`-0,001` và `-0,008`). **Đóng theo luật dừng**; mức tăng `+0,022` thấy ban đầu không lặp lại.

**IC của mô hình sự kiện có phải chỉ là chi phí?** Không. 8.754 sự kiện, 2017–2019: IC với lãi ròng / với phần hướng đã bỏ chi phí là Ridge `+0,023 / +0,022`,
LightGBM `+0,031 / +0,028` (khoảng 90% `[0,005; 0,047]`). Tín hiệu hướng rất nhỏ, 2017 gần 0, chưa bù được phí 60 phút;
khoảng này cũng lấy từ bootstrap theo tuần và chưa so với nhãn dịch, nên chưa chắc khác 0.

## 4. Tất cả các hướng, theo công đoạn

**Làm trước** = đáng làm ngay; **Thử** = đáng thử sau; **Thấp** = ít giá trị; **Đóng** = đã thử hoặc số đo đủ để bỏ.

### 4.1 Chọn bài toán
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| Gộp loại sự kiện × nhóm tài sản, mọi ngày thường làm đối chứng | **Làm trước** | Trôi giá trước tin lặp lại giữa 2011–2015 và 2016–2019: tương quan 0,32–0,40, p 0,015–0,025 [S] |
| Dự báo biến động, xác suất chạm | **Thử** | Mạnh, nhưng chỉ phục vụ khối lượng, dừng lỗ, chi phí |
| Dự báo khi nào carry có lãi | Thử | Đúng nguồn lãi của FX2, nhưng chỉ có 1–2 chu kỳ lãi suất |
| Dự báo spread, khả năng khớp | Thử | Chỉ vàng và BTC có spread đáng kể |
| Hướng 1–5 ngày FX | Dừng tinh chỉnh | Chưa vượt nhãn xáo [K]; chỉ còn việc sửa lỗi và chấm lại ở mục 5, bước 1 |
| Hướng trong ngày 30–240 phút | Đóng | 0/288 và 0/160 ô có ý nghĩa [P] |
| Lọc lệnh bằng ML cho FOMC, CPI, đáo hạn | Đóng | Cần IC khoảng 0,2–0,3; không kiểm chứng được [S] |
| Lọc Gotobi bằng ML | Đóng | 0,93 → 0,33 [P]; còn một phép thử cuối trên EURJPY, GBPJPY |
| Phân loại chế độ, thời gian tới sự kiện, xếp hạng chéo | Thấp | Quá ít chế độ hoặc quá ít mã |

### 4.2 Dữ liệu, lấy mẫu, sự kiện
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| Thêm loại sự kiện (ISM, UMich, BoE, đấu giá, đáo hạn) và năm 2011–2014 | **Làm trước** | Tăng mẫu cho mô hình gộp |
| Đếm mẫu độc lập, không đếm dòng | **Làm trước** | 92–98 nghìn dòng 5 phút chỉ tương đương khoảng 4 nghìn nhãn [S] |
| Chỉ giao dịch khi spread/biến động ở nhóm rẻ nhất | Đóng (2026-12-24) | Không nhánh nào đạt. Số của Canopy (2,06 → 3,09, giai đoạn hai 2,69) là lọc theo khối lượng giao dịch, chỉ tương tự |
| Lãi suất chính sách từng nước (ECB, BIS) | **Làm trước** | Cần để sửa swap, miễn phí |
| FX và vàng 2012–2014 để kiểm độ bền | Thử | Làm IC FX2 gần như biến mất [S] |
| Thêm 2012–2014 vào tập học FX2 | Đóng | IC -0,03 [S] |
| Học trên G10, giao dịch 2 cặp | Thấp | IC +0,003 đến +0,007 [S] |
| Nến tick/khối lượng, phát hiện sự kiện bằng mô hình, dữ liệu giả lập | Thấp | Nguồn CFD không có khối lượng thật; không thêm thông tin về hướng |

### 4.3 Nhãn và trọng số
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| Trung bình nhiều kỳ hạn 1, 2, 5 ngày | **Đóng** | Xem mục 3 |
| Chuẩn hoá hạng (winsor + Gauss) | Thử | +0,013 IC, trong nhiễu [S] |
| Nhãn trừ swap | Dùng công thức | `k = 0,5` chính là công thức này, không phải tham số [S] |
| Trọng số giảm theo thời gian, nửa đời 1 năm | Thử | Dương nhỏ [S]; Canopy cho kết quả ngược |
| Đa nhiệm (lợi nhuận + biến động) | Thử | Có thể điều hoà mô hình [Đ] |
| Phần dư theo USD, bỏ chia biến động | Đóng | Đều làm giảm IC [S] |
| Nhị phân, ba lớp, triple barrier | Đóng | Kém nhãn liên tục [P] |
| Trọng số độc nhất, trend scanning, nhãn chưng cất | Thấp | Hằng số trên dữ liệu ngày, hoặc trùng với trung bình seed |

### 4.4 Feature và biểu diễn
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| HAR + VIX + lịch để dự báo biến động | **Thử** | Xem mục 1 |
| Kiểm trôi dữ liệu và độ ổn định dấu trước khi dựng mô hình | **Làm trước** | Chỉ 2/45 feature giữ dấu ít nhất 7/8 năm, đúng mức ngẫu nhiên [S] |
| Mô hình tuyến tính có ràng buộc dấu, 20+ tài sản, 3–5 nhân tố | Thử | Cách điều hoà hợp nhất với mẫu nhỏ [Đ] |
| Thêm cột mã và thống nhất chiều USD, bỏ mức thô, sửa bản công bố | Sửa cho đúng | Không kỳ vọng lãi |
| Chọn feature ổn định (stability selection), feature giả làm mốc | Thử | Rẻ, chủ yếu để loại |
| Feature tick cho hướng, dẫn trước giữa tài sản, COT, GRU, PLS cho S2 | Đóng | Đã thử, âm hoặc sập OOS [P] |
| Feature lãi suất | Thấp | Không cải thiện [S] |
| Học tự giám sát trên M1/tick | Thử sau | 20–40 giờ, hợp với biến động hơn là hướng |
| MiniRocket | Thử sau | Chỉ cho độ lớn |
| Mô hình nền chuỗi thời gian, autoencoder, wavelet, signature | Thấp | Yếu với lợi nhuận ngày; mô hình nền có thể đã thấy giai đoạn kiểm tra |
| Văn bản Fed/ECB chấm bằng LLM | Thấp | Khoảng 8 cuộc họp mỗi năm; LLM đã biết chuyện xảy ra sau đó |

### 4.5 Mô hình, loss, tinh chỉnh, ghép
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| Ít nhất 20 seed cho MLP | **Làm trước** | Tương quan giữa 2 seed 0,31 [S]; hai bộ 20 seed tương quan 0,90 [K] |
| Phạt mạnh cố định, không dò | **Làm trước** | Ridge phẳng từ 1e3 đến vô cùng; dò tham số mất 0,086 IC trên chỉ số Mỹ [S] |
| Kéo mô hình về luật kinh tế thay vì về 0 | Thử | Làm rõ phần ML đóng góp |
| Gộp một phần theo mã và sự kiện | **Làm trước** | Lõi của mô hình sự kiện gộp |
| Chính sách tuyến tính có phí và swap trong mục tiêu | Thử | Một cấu hình duy nhất |
| Trung bình nhiều cửa sổ, kỳ hạn, họ mô hình | Thử | Giảm phương sai; trên FX2 chưa hơn bản gốc [S] |
| Trung bình vị thế theo seed thay vì điểm số | Thử | Canopy: hơn ở phần lớn phép thử [S] |
| Mô hình bảng học theo ngữ cảnh (TabICLv2) | Thử | Một lần chạy, không dò; cần cài thêm và xem giấy phép |
| Ràng buộc đơn điệu, EBM | Thử | Cho độ lớn và chi phí |
| Tinh chỉnh MLP, GBDT, CatBoost cho hướng | Đóng | 30 cấu hình MLP không khác nhau [S]; LightGBM không thắng RankIC [S] |
| GRU, TCN, transformer trên nến ngày | Đóng | Quá ít dòng |
| GRU, TCN, transformer trên nến 15 phút | Đóng cho hướng giá | ic không hơn ridge, transformer âm trên 2017–2019; biến động thì LightGBM ngang GRU ([báo cáo](explore_deep_models_2012_2019.md)) [K] |
| RL (DQN, PPO, FQI, tối ưu thẳng lãi) | Đóng cho hướng giá | Không hơn mô hình thường ([báo cáo](explore_rl_2012_2016.md)); chỉ thử lại khâu vào, ra lệnh khi đã có nhánh lãi [K] |
| Trộn chuyên gia, học trực tuyến, stacking, Optuna | Thấp | Cần nhiều năm mới phân biệt được |
| Loss Sharpe khả vi, loss đuôi, loss hạng | Thấp | Chỉ 2 mã, dễ thuộc lòng Dev |

### 4.6 Từ điểm số đến tiền
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| FX2: hiệu chỉnh điểm thành lãi ròng kỳ vọng, chỉ vào khi dương | Thử | Dự báo thô lớn gấp 3–4 lần thực tế nên swap bị xem nhẹ [S] |
| Một đơn vị rủi ro cho mọi nhánh, InvVol cửa sổ mở rộng | **Làm trước** | Hơn InvVol120 khoảng 0,05; trần của cả công đoạn chỉ 0,02 so với EW [S] |
| Độ trễ Gotobi 0,2 / 1 / 2 / 5 giây | **Làm trước** | Phút đầu mang phần lớn lợi thế [S] |
| Kiểm ký quỹ và lỗ đuôi | **Làm trước khi chạy thật** | Pre-FOMC có thể cần khoảng 6 lần vốn danh nghĩa [S] |
| Chỉnh khối lượng theo HAR | Thử | +0,12, khoảng 95% `[-0,10; +0,35]` [S] |
| Chọn phút vào lệnh vàng theo spread | Thử | Tối đa khoảng 2 bp |
| Kelly thu nhỏ, giám sát suy yếu | Thử khi gần chạy thật | Phát hiện nhánh chết mất 4–7 năm [S] |
| Trần trọng số 0,35, bỏ nhánh vừa lỗ, bandit | Đóng | -0,05 đến -0,29 [S] |
| Lệnh chờ cho Gotobi, thoát bằng mô hình, chỉnh theo xác suất chạm | Đóng | Đều làm giảm lãi [S, P] |

### 4.7 Kiểm định và quy trình
| Hướng | Xếp hạng | Lý do ngắn |
|---|---|---|
| Nhãn dịch thời gian cho cả quy trình | **Làm trước** | Giá trị p trung thực |
| Tín hiệu giả làm cổng | **Làm trước** | Phân biệt "không có tín hiệu" với "không học được" |
| So sánh cặp có khoảng tin cậy | **Làm trước** | Hai biến thể tương quan 0,9 phải chênh 0,50 Sharpe mới phân biệt được trong 5 năm [S] |
| Sổ ghi mọi cấu hình Dev, tối đa 3 cấu hình mỗi ý tưởng | **Làm trước** | Các CSV Dev đã có khoảng 2.900 dòng kết quả [S] |
| Hiệu chỉnh nhiều phép thử (Romano–Wolf), Sharpe khấu trừ | Thử | |
| CPCV, PBO | Thử | Chỉ để xếp hạng trên Dev |
| Tác tử LLM sinh ý tưởng | Thử | Phải ghi sổ, nêu cơ chế và dấu trước |
| Holdout tái sử dụng có nhiễu | Thấp | 2020–2024 đã được nhìn |
| Giám sát trôi khi chạy thật | Khi chạy thật | |

## 5. Lộ trình đề xuất

1. **[Xong: FX2 +0,78, carry +1,09, thôi gọi là nhánh ML]** **Sửa lỗi rồi chấm lại FX2 đúng một lần** (trial loại `fixes:`). Swap có lãi suất EUR và JPY, phí vàng, không vào lệnh kéo dài quá 6 đêm, dựng lại bảng. 20 seed,
   giữ `k = 0,5`, kèm luật carry cùng swap. Dừng: nếu FX2 không thắng carry (khoảng 90% của chênh lệch trên 0) thì không gọi là nhánh ML nữa. **Đọc 2020–2024, cần Quang duyệt.**
2. **[Xong: `goldenforest.validate`, sổ `research/dev_ledger.jsonl`]** **Bộ kiểm định dùng chung:** 20 seed, nhãn dịch, tín hiệu giả, so sánh cặp, sổ ghi Dev.
3. **[Xong, đóng: không hơn lịch giả, [báo cáo](explore_pooled_events_2011_2019.md)]** **Mô hình sự kiện gộp:** loại sự kiện × nhóm tài sản, 2011–2019, co về trung bình nhóm, bỏ từng loại sự kiện ra để kiểm. Dừng: nếu tương quan dự báo thấp hơn mốc 95%
   của ngày sự kiện giả.
4. **[Xong, không áp dụng: Sharpe gộp giảm 0,23, [báo cáo](explore_vol_sizing_2015_2019.md)]** **Biến động HAR + một đơn vị rủi ro cho mọi nhánh.** Dừng: nếu Sharpe gộp tăng dưới 0,05 thì chỉ giữ cho chi phí và nhãn.
5. **[Xong, không áp dụng: không nhánh nào đạt, [báo cáo](explore_cost_vol_filter_2012_2019.md)]** **Lọc theo spread/biến động rẻ nhất**, một ngưỡng cố định. Dừng: nếu không hơn phân vị 90 của các tập con ngẫu nhiên cùng số lệnh ở cả hai nửa Dev.
6. **[Đề xuất bỏ, 2026-12-23: xu hướng, xếp hạng chéo và ML chậm trên cùng 49 mã đã âm]** **Một lần chạy mô hình tuyến tính ràng buộc dấu trên 20+ tài sản.** Dừng: nếu không thắng cách cộng dấu đều trong 4/5 năm thì đóng ML đoán hướng ngày.

## 6. Giới hạn

- Phép dịch nhãn chỉ có 40 lần và chỉ so ở mức 10 seed.
- 8 cặp G10 có chung USD và JPY với FX2, nên không hoàn toàn là dữ liệu mới.
- Các phép đo trên Dev dùng chung ba năm 2017–2019, nên không độc lập với nhau.
- Tài liệu học thuật được đọc ở mức tóm tắt.
- Phần `research/private` của Canopy không được đọc, nên thiếu một số kết quả (thư viện GBDT, MDA theo cụm, ngân sách Optuna).
