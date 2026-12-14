# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603670
- **Họ và tên:** Hoàng Hải Long
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng ảo (bị thổi phồng): các khung cùng một cảnh gần giống nhau rơi vào cả train lẫn val, model chỉ "nhớ" cảnh chứ không thật sự nhận diện được ca đêm mưa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng rất ít hoặc còn giảm: nhãn thiếu vật dạy model bỏ sót người, vật ma làm tăng báo nhầm; Recall ban ngày cũng giảm nhẹ. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không: cỡ mẫu hiệu dụng Kish ESS ≈ 24 (không phải 360) vì lặp lại không thêm thông tin mới, chỉ tăng nguy cơ học thuộc. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (targeted DR) tốt hơn; nhiễu quá rộng (78 %, ±340 %) phá hỏng đặc trưng và làm giảm cả Recall ban ngày. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Recall/F1 của nhóm ban ngày `day_clear` trên tập val thật giảm quá 2 % so với `v1`; có thể kèm ECE tăng (độ tin cậy kém hiệu chuẩn). |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0,944, đêm mưa `night_rain` = 0,383, `macro_recall` = 0,815 (cp1_audit.json).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0,864, độ thổi phồng `optimism_gap` = 0,480 (0,864 − 0,383). Bản chia sai có 216 cảnh dùng chung, 432 khung val bị rò rỉ (100 %); bản chia đúng và `group_scene_split` đều 0 cảnh dùng chung.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Với chia đúng, `overall.recall` = 0,840 trông ổn vì ba lát cắt dễ (`day_clear` 0,944, `day_occluded` 1,0, `night_clear` 0,933) chiếm phần lớn khung, còn `night_rain` chỉ 120/612 khung nên bị trung bình hoá. Với chia sai, khung liền kề cùng cảnh nằm ở cả train và val nên model chỉ cần "nhớ cảnh": `overall.recall` lên 0,972, `night_rain` lên 0,864. Trên biểu đồ, cột chia sai (cam) của đêm mưa cao hơn hẳn cột chia đúng (xanh, ~38 %), ba nhóm còn lại gần bằng nhau. Vì vậy phải đo theo lát cắt và chia theo cảnh.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Sau lọc Label Trust còn 440, `retention_rate` = 0,688. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 200 = 66 thiếu vật + 66 lệch hộp + 68 vật ma | Precision mẫu sạch trên tập kiểm tay = 1,0 (`dirty_rejection_recall` 1,0); tập kiểm tay chỉ 47 mẫu giữ lại nên chưa đủ kết luận mạnh. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 123 = 20 rò rỉ val + 103 trùng lặp | Từ 440 còn 317 sau dedup/decontam; chọn theo ngân sách thông tin còn 140. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,27 | So với số lượt danh nghĩa = 852 (chỉ ~0,253 lần); 852 mẫu mới độc lập thì ESS = 852. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0,258, khoảng cách chuẩn L2 `mean_l2_gap` = 8,055. Làm sạch pool mô phỏng: 420 mẫu, loại 9 không hữu hạn + 4 ngoại lai, giữ 407 (cp4_sim_adapt.json).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):

  | Cấu hình | `night_rain_recall` | `day_clear_recall` | `day_clear_f1` | `macro_recall` |
  |---|---|---|---|---|
  | `real_only` | 0,383 | 0,944 | 0,955 | 0,815 |
  | `raw_sim` | 0,583 | 0,494 | 0,543 | 0,713 |
  | `wide_dr` | 0,667 | 0,933 | 0,939 | 0,867 |
  | `targeted_dr` | 0,950 | 0,922 | 0,920 | 0,935 |

  `raw_sim` tăng đêm mưa nhưng làm sập ban ngày (0,494) do chưa thu hẹp khoảng cách miền. `wide_dr` giữ ban ngày nhưng đêm mưa chỉ 0,667. `targeted_dr` cho đêm mưa và `macro_recall` cao nhất, đổi lại ban ngày giảm nhẹ (F1 0,955 → 0,920).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,3; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,45, 0,65, 0,85 (F1 ban ngày 0,907 / 0,869 / 0,827 < sàn 0,915). Trong các tỷ lệ hợp lệ (0–0,3), 0,3 có đêm mưa cao nhất (0,967) với F1 ban ngày 0,917, sát sàn.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,75 (FPR ban ngày = 0,039), sai số hiệu chuẩn `ECE` = 0,026 (`v1`: 0,041). Tại ngưỡng này đêm mưa F1 = 0,909, recall = 0,833.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0,383, F1 ban ngày = 0,955.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0,55, F1 ban ngày = 0,694.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0,967, F1 ban ngày = 0,917 (ngưỡng mặc định). Sau ngưỡng 0,75 (`candidate_v2.json`): đêm mưa recall 0,833, `day_clear` F1 0,906.
  - Lưu ý: sau hiệu chuẩn, F1 `day_clear` 0,906 < sàn 0,915 và recall `night_clear` còn 0,7 (`v1`: 0,933); cổng bảo vệ chưa được kiểm lại sau khi đổi ngưỡng.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Đường này tăng gần đơn điệu theo `α` (0,533 → 0,96 tại α = 0,85) vì tập kiểm tra chứa chính loại ảnh sinh mà model học thêm, nên nó đo mức quen artefact chứ không đo năng lực trên cảnh thật. Theo nó, α tốt nhất là 0,85, đúng lúc F1 ban ngày thật rơi còn 0,827 (quên nhóm cũ).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`audit.py`, `optimism_gap`): sai dấu `honest − leaky` → sửa `leaky − honest`; nếu không, độ thổi phồng ra −0,480 và che mất rò rỉ cảnh.
  - `B2` (`label_trust.py`, `box_area`): hộp ngược ra diện tích dương → chặn rộng/cao ≥ 0; nếu không, IoU sai và bộ lọc có thể giữ nhầm hộp lệch/vật ma (suy luận).
  - `B3` (`sim_adapt.py`, `channel_mean_std`): mean/std toàn cục thay vì theo kênh → `axis=0`; nếu không, ước lượng gap và nhiễu Targeted DR không khớp log thật (suy luận).
  - `B4` (`mixing.py`, `expected_calibration_error`): trung bình đều qua bin thay vì trọng số `n_b/N` → sửa trọng số; nếu không, ECE sai và không đáng tin khi quyết định phát hành.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Đúng.** Đêm mưa 0,864 (chia khung) so với 0,383 (chia cảnh), thổi phồng 0,480, lớn hơn em dự đoán.
  2. **Đúng một phần.** Trộn chưa lọc làm đêm mưa tăng lên 0,55 (không "rất ít"), còn F1 ban ngày giảm mạnh 0,955 → 0,694 (không "nhẹ").
  3. **Đúng hướng, sai số.** ESS = 215,27 so với 852 lượt danh nghĩa; 24 và 360 chỉ là giả định của em, không có trong `results/`.
  4. **Đúng hướng chính.** `targeted_dr` hơn `wide_dr` (0,950 so với 0,667), nhưng `wide_dr` gần như không hại ban ngày (0,933); `raw_sim` mới hại nhất (0,494).
  5. **Đúng, kèm chỗ lệch.** Ở α = 0,85, F1 ban ngày giảm 0,128 (vượt xa 2 %); nhưng ECE chỉ tăng nhẹ (0,046 so với 0,041) nên không phải tín hiệu cảnh báo tốt.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. Đánh giá trên tập giữ lại theo cảnh chưa dùng để chọn `α` và ngưỡng (hiện chọn trên cùng `real_val` 120 khung đêm mưa, dễ quá khớp).
  2. Chạy lại cổng bảo vệ cho mọi lát cắt sau khi đổi ngưỡng; nếu `day_clear` vẫn dưới sàn thì hạ ngưỡng hoặc giảm `α`.
  3. Bootstrap theo cảnh để có khoảng tin cậy cho recall đêm mưa, F1 ban ngày và ECE.
  4. Kiểm thử vòng kín và giám sát trôi `dropout_p` (hiện 0,258) trên log đêm mưa mới.