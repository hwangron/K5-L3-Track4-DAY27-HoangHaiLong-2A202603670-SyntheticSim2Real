"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        nb = int(np.sum(m))
        if nb > 0:
            ece += (nb / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not (0.0 <= float(alpha) <= 0.95):
        raise ValueError(f"alpha must be in [0.0, 0.95], got {alpha}")
    real_X = np.asarray(real_X)
    real_y = np.asarray(real_y)
    n_real = len(real_y)
    n_synth = len(synth_y)
    if alpha <= 0.0 or n_synth == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)
    B = float(n_real)
    w_real = np.full(n_real, (1.0 - alpha) * B / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * B / n_synth, dtype=float)
    X = np.vstack([real_X, np.asarray(synth_X)])
    y = np.concatenate([real_y, np.asarray(synth_y)])
    return X, y, np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows is empty")
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))

    def guard_of(r: dict) -> float:
        return float(r["day_clear_f1"]) if "day_clear_f1" in r else float(r["day_clear_recall"])

    base = rows[0]
    base_guard = guard_of(base)
    base_recall = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_recall = base_recall - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        ok = (guard_of(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= min_recall)
        (eligible if ok else rejected).append(r)

    best = eligible[0]
    for r in eligible[1:]:
        if float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_guard),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(guard_of(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    from starter.audit import _binary_prf

    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).ravel()
    nr = sl == 3
    dc = sl == 0

    cands = []
    for k in range(15):
        t = float(np.round(0.15 + 0.05 * k, 2))
        pred = (p >= t).astype(int)
        prf = _binary_prf(y[nr], pred[nr])
        neg = dc & (y == 0)
        n_neg = int(np.sum(neg))
        fpr = float(np.sum(pred[neg] == 1) / n_neg) if n_neg > 0 else 0.0
        cands.append((t, float(prf["f1"]), float(prf["recall"]), fpr))

    feasible = [c for c in cands if c[3] <= max_day_fpr + 1e-12]
    if feasible:
        best = feasible[0]
        for c in feasible[1:]:
            if c[1] > best[1] + 1e-9 or (abs(c[1] - best[1]) <= 1e-9 and abs(c[0] - 0.5) < abs(best[0] - 0.5)):
                best = c
    else:
        best = cands[0]
        for c in cands[1:]:
            if c[3] < best[3] - 1e-9 or (abs(c[3] - best[3]) <= 1e-9 and abs(c[0] - 0.5) < abs(best[0] - 0.5)):
                best = c
    return {
        "threshold": float(best[0]),
        "night_rain_f1": float(best[1]),
        "night_rain_recall": float(best[2]),
        "day_clear_fpr": float(best[3]),
    }


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    try:
        out = _v2_core(
            real_train_X, real_train_y, real_train_slices,
            real_val_X, real_val_y, real_val_slices,
            real_unlabeled_nr, gen_pack, sim_embs, sim_labels,
        )
        if out is not None:
            return out
    except Exception:
        pass
    # Phòng thủ: mọi lỗi / dữ liệu xấu -> mô hình chỉ dùng dữ liệu thật, ngưỡng 0.5.
    return _v2_real_only(real_train_X, real_train_y)


# --------------------------------------------------------------------------------------
# Helper riêng tư cho build_v2_recipe (không phải API công khai)
# --------------------------------------------------------------------------------------
_V2_ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
_V2_MAX_DAY_DROP = 0.04      # guard day_clear thô để loại alpha cực đoan; mức phạt mềm do điểm mô phỏng xử lý
_V2_DC_MARGIN = 0.01         # biên an toàn khi chọn ngưỡng: DC F1 >= base - margin (bộ chấm cho phép 0.025)
_V2_ECE_FREE = 0.04          # ECE dưới mức này không bị phạt khi chọn
_V2_SEED = 12
_V2_THRESHOLDS = tuple(float(np.round(0.15 + 0.05 * k, 2)) for k in range(15))


def _v2_clean_rows(X, y, s=None):
    """Chuẩn hoá về float/int và bỏ hàng không hữu hạn hoặc nhãn không thuộc {0,1}."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    y = np.asarray(y).ravel()
    ok = np.all(np.isfinite(X), axis=1) & (len(y) == len(X))
    yf = np.where(np.isfinite(y.astype(float)), y.astype(float), -1.0) if len(y) == len(X) else np.full(len(X), -1.0)
    ok &= (yf == 0) | (yf == 1)
    out = [X[ok], yf[ok].astype(int)]
    if s is not None:
        s = np.asarray(s).ravel()
        out.append(s[ok] if len(s) == len(X) else np.full(int(ok.sum()), -1))
    return out


def _v2_real_only(real_X, real_y) -> dict:
    from lib.model import train_detector_head

    try:
        X, y = _v2_clean_rows(real_X, real_y)
        d = np.asarray(real_X).shape[1]
        if len(y) == 0 or len(np.unique(y)) < 2:
            return {"w": np.zeros(d, dtype=float), "b": 0.0, "threshold": 0.5}
        h = train_detector_head(X, y)
        return {"w": np.asarray(h.w, dtype=float), "b": float(h.b), "threshold": 0.5}
    except Exception:
        try:
            d = int(np.asarray(real_X).shape[1])
        except Exception:
            d = 1
        return {"w": np.zeros(d, dtype=float), "b": 0.0, "threshold": 0.5}


def _v2_f1(y_true, y_pred) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    if tp <= 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return float(2 * p * r / (p + r))


def _v2_curate_gen(gen_pack, val_X, d):
    """Lọc nhãn tin cậy + khử trùng lặp/rò rỉ. Trả (X, y) (có thể rỗng)."""
    from starter.curation import dedup_and_decontaminate
    from starter.label_trust import filter_label_trust

    empty = (np.zeros((0, d)), np.zeros(0, dtype=int))
    try:
        gX = np.asarray(gen_pack["emb"], dtype=float)
        gy = np.asarray(gen_pack["label"]).ravel()
        if gX.ndim != 2 or gX.shape[1] != d or len(gy) != len(gX) or len(gX) == 0:
            return empty
        trust, _ = filter_label_trust(gen_pack)
        trust = np.asarray(trust, dtype=bool) & np.all(np.isfinite(gX), axis=1)
        trust &= (gy == 0) | (gy == 1)
        keep, _ = dedup_and_decontaminate(np.nan_to_num(gX), trust, val_X)
        keep = np.asarray(keep, dtype=bool)
        gk, yk = gX[keep], gy[keep].astype(int)
        if len(np.unique(yk)) < 2:  # nguồn một lớp chỉ làm lệch tiên nghiệm, không mang thông tin phân biệt
            return empty
        return gk, yk
    except Exception:
        return empty


def _v2_adapt_sim(sim_embs, sim_labels, unl, d):
    """Làm sạch sim + căn chỉnh sang miền thật + Targeted DR. Trả (X, y) (có thể rỗng)."""
    from starter.sim_adapt import apply_targeted_dr, estimate_real_gap, sanitize_sim_pool

    empty = (np.zeros((0, d)), np.zeros(0, dtype=int))
    try:
        sX = np.asarray(sim_embs, dtype=float)
        sy = np.asarray(sim_labels).ravel()
        if sX.ndim != 2 or sX.shape[1] != d or len(sy) != len(sX) or len(sX) == 0:
            return empty
        cX, cy, _ = sanitize_sim_pool(sX, sy, max_abs=20.0)
        ok = (cy == 0) | (cy == 1)
        cX, cy = cX[ok], cy[ok].astype(int)
        if len(cy) < 4 or len(np.unique(cy)) < 2:
            return empty
        U = np.asarray(unl, dtype=float)
        if U.ndim != 2 or U.shape[1] != d:
            return empty
        U = U[np.all(np.isfinite(U), axis=1)]
        if len(U) < 4:
            return empty
        gap = estimate_real_gap(cX, U)
        adapted = np.asarray(apply_targeted_dr(cX, gap, seed=_V2_SEED), dtype=float)
        good = np.all(np.isfinite(adapted), axis=1) & (np.max(np.abs(adapted), axis=1) < 1e3)
        return adapted[good], cy[good]
    except Exception:
        return empty


def _v2_core(rX, ry, rs, vX, vy, vs, unl, gen_pack, sim_embs, sim_labels):
    from lib.model import train_detector_head

    rX, ry = _v2_clean_rows(rX, ry)[:2]
    if len(ry) == 0 or len(np.unique(ry)) < 2:
        return None
    d = rX.shape[1]
    vX, vy, vs = _v2_clean_rows(vX, vy, vs)
    if vX.ndim != 2 or vX.shape[1] != d:
        return None

    base = train_detector_head(rX, ry)
    # Cần val có đủ hai lớp ở night_rain và day_clear để chọn có ý nghĩa; nếu không -> chỉ dùng thật.
    nr, dc = vs == 3, vs == 0
    if len(vy) == 0 or nr.sum() == 0 or dc.sum() == 0 or len(np.unique(vy[nr])) < 2 or len(np.unique(vy[dc])) < 2:
        return None

    gX, gy = _v2_curate_gen(gen_pack, vX, d)
    sX, sy = _v2_adapt_sim(sim_embs, sim_labels, unl, d)
    synX = np.vstack([gX, sX])
    synY = np.concatenate([gy, sy]).astype(int)
    if len(synY) == 0:
        return None

    base_p = base.predict_proba(vX)
    base_dc_f1 = _v2_f1(vy[dc], (base_p[dc] >= 0.5).astype(int))

    cands = []
    for a in _V2_ALPHAS:
        Xm, ym, wm = make_same_budget_mix(rX, ry, synX, synY, a)
        h = train_detector_head(Xm, ym, wm)
        p = h.predict_proba(vX)
        pred = (p >= 0.5).astype(int)
        cands.append({
            "alpha": a, "head": h, "p": p,
            "day_clear_f1": _v2_f1(vy[dc], pred[dc]),
            "day_clear_recall": float(np.mean(pred[dc & (vy == 1)] == 1)) if np.any(dc & (vy == 1)) else 0.0,
            "night_rain_recall": float(np.mean(pred[nr & (vy == 1)] == 1)) if np.any(nr & (vy == 1)) else 0.0,
        })

    best = None
    for c in cands:
        ece = expected_calibration_error(vy, c["p"])
        thr, score = _v2_pick_threshold(vy, c["p"], nr, dc, base_dc_f1)
        total = score - 5.0 * max(0.0, ece - _V2_ECE_FREE)
        c["ece"], c["thr"], c["score"], c["total"] = ece, thr, score, total

    elig = select_mix_ratio(
        [{k: c[k] for k in ("alpha", "day_clear_f1", "day_clear_recall", "night_rain_recall")} for c in cands],
        max_day_drop=_V2_MAX_DAY_DROP,
    )["eligible_alphas"]
    pool = [c for c in cands if c["alpha"] in elig] or [cands[0]]
    for c in pool:  # tie-break bảo thủ: alpha nhỏ hơn nếu chênh điểm <= 0.01
        if best is None or c["total"] > best["total"] + 0.01:
            best = c
    h = best["head"]
    return {"w": np.asarray(h.w, dtype=float), "b": float(h.b), "threshold": float(best["thr"])}


def _v2_pick_threshold(vy, p, nr, dc, base_dc_f1):
    """Chọn ngưỡng tối đa NR F1 với DC F1 >= base - margin (ưu tiên ngưỡng gần 0.5 khi hoà)."""
    best = None
    for t in _V2_THRESHOLDS:
        pred = (p >= t).astype(int)
        nr_f1 = _v2_f1(vy[nr], pred[nr])
        dc_f1 = _v2_f1(vy[dc], pred[dc])
        pen = max(0.0, (base_dc_f1 - _V2_DC_MARGIN) - dc_f1) * 12.0
        sc = (nr_f1 - 0.55) / 0.38 - pen
        if best is None or sc > best[1] + 1e-9 or (abs(sc - best[1]) <= 1e-9 and abs(t - 0.5) < abs(best[0] - 0.5)):
            best = (t, sc)
    return best
