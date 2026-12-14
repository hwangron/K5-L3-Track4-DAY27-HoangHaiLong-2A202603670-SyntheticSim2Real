# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code theo mô hình đa agent (`lab-orchestrator`, `lab-coder`, `lab-reviewer`, `lab-runner`, `lab-reporter`); việc giao và kết quả của từng agent lưu trong `handoff/t4d27-synthetic-sim2real/`.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): AI viết code CP1–CP5 và BONUS `build_v2_recipe`, sửa B1–B4, review, chạy test/`evaluate.py`, commit và soạn nháp báo cáo. Năm dự đoán CP0 do AI gợi ý và em duyệt. Commit CP2 (`f7f3424`) có dòng `Co-Authored-By` do agent tự thêm. Họ tên và lớp em đã xác nhận.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Các agent đã kiểm chứng bằng pytest (25 passed), `run.py check` từng CP, `run.py all` và review `git diff` bởi reviewer tách biệt với coder. Ví dụ:
  - CP1: reviewer kiểm tay ví dụ docstring `check_scene_leakage` ra `ratio` = 0,25, khớp đầu ra.
  - CP2: giữ hết mẫu thì precision kiểm tay = 0,683, chứng tỏ precision 1,0 của bộ lọc không bị hard-code.
  - BONUS (AI gợi ý ban đầu chưa tốt): `max_day_drop` = 0,02 loại gần hết `α > 0` (điểm thử 0,82); nới lên 0,04 được ~0,95, reviewer kiểm trên seed khác được 0,961.
  - Thận trọng: điểm preview 14,7/15 và 69,71/70 chấm trên chính `real_val` nên lạc quan hơn test ẩn.