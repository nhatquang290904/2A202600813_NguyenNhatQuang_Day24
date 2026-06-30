# LLM Judge Bias Report — Phase B

**Sinh viên:** Nguyen Nhat Quang - 2A202600813
**Ngày:** 2026-06-30
**Judge model:** `llama-3.1-8b-instant` (Groq, OpenAI-compatible)

> Mỗi câu được chấm bằng **swap-and-average**: judge so `model_answer` (slot A) với
> `ground_truth` (slot B) — chạy 2 lần đảo thứ tự. **judge_label = GOOD(1)** nếu điểm tuyệt đối
> trung bình của model_answer (avgA) ≥ 0.5, ngược lại BAD(0). Lý do không dùng "winner": bản
> gold gần như luôn thắng pairwise ⇒ winner không phải tín hiệu đúng/sai dùng được; điểm tuyệt
> đối của model_answer mới khớp được với nhãn người.

---

## 1. Pairwise + Swap-and-Average Results (10 câu human-labeled)

| qid | Winner P1 | Winner P2 (đã quy về A/B gốc) | Final | Consistent? | avgA | avgB |
|---|---|---|---|---|---|---|
| 1  | B | B | B | ✓ | 0.65 | 0.90 |
| 5  | B | B | B | ✓ | 0.30 | 0.95 |
| 12 | B | B | B | ✓ | 0.50 | 0.90 |
| 21 | A | B | tie | ✗ | 0.85 | 0.85 |
| 23 | B | B | B | ✓ | 0.55 | 0.95 |
| 29 | B | B | B | ✓ | 0.60 | 0.90 |
| 33 | B | B | B | ✓ | 0.50 | 0.90 |
| 41 | B | B | B | ✓ | 0.15 | 0.85 |
| 46 | B | B | B | ✓ | 0.65 | 0.90 |
| 50 | B | B | B | ✓ | 0.30 | 0.95 |

**Position bias rate:** **10%** (1/10 — chỉ qid 21 không nhất quán: P1 chọn A, P2 chọn B → final=tie).

---

## 2. Cohen's κ Analysis

**Human labels:** `human_labels_10q.json` (5 nhãn 1, 5 nhãn 0)
**Judge labels:** từ avgA ≥ 0.5

| Question ID | Human Label | Judge Label | avgA | Agree? |
|---|---|---|---|---|
| 1  | 1 | 1 | 0.65 | ✓ |
| 5  | 0 | 0 | 0.30 | ✓ |
| 12 | 1 | 1 | 0.50 | ✓ |
| 21 | 1 | 1 | 0.85 | ✓ |
| 23 | 1 | 1 | 0.55 | ✓ |
| 29 | 0 | 1 | 0.60 | ✗ |
| 33 | 1 | 1 | 0.50 | ✓ |
| 41 | 0 | 0 | 0.15 | ✓ |
| 46 | 1 | 1 | 0.65 | ✓ |
| 50 | 0 | 0 | 0.30 | ✓ |

**Observed agreement:** 9/10
**Cohen's κ:** **0.783**
**Interpretation:** **substantial** (Landis–Koch 0.6–0.8) — **vượt ngưỡng bonus κ > 0.6.**

Ca lệch duy nhất là **qid 29** (tạm ứng 8 triệu quá hạn): human chấm 0 vì câu trả lời *thiếu*
"cần thêm Kế toán trưởng" và sai cách tính phí phạt; judge 8B cho avgA=0.60 (qua ngưỡng) vì nội
dung *bề mặt* vẫn hợp lý — đây là loại lỗi thiếu-chi-tiết mà model nhỏ khó bắt.

---

## 3. Verbosity Bias

Trong các case có winner rõ ràng (không tie) — tổng **9** case (tất cả đều B = ground_truth thắng):
- A thắng + A dài hơn B: **0 / 9**
- B thắng + B dài hơn A: **9 / 9**
- **Verbosity bias rate:** **1.00**

**Kết luận:** Con số 1.00 trông đáng báo động nhưng **bị nhiễu (confounded)**: ở đây B luôn là
`ground_truth` — vừa *đúng/đầy đủ hơn* lại vừa *dài hơn* model_answer (vốn rất cô đọng). Vì vậy
"người thắng dài hơn" không chứng minh judge thiên vị độ dài, mà chỉ phản ánh gold vừa tốt vừa
dài. Muốn đo verbosity bias *sạch* phải so hai câu trả lời **cùng độ đúng nhưng khác độ dài** —
đó là hạn chế của thiết kế "so với gold" của bài lab này.

---

## 4. Nhận xét chung

> **(1)** κ = 0.783 (substantial) ⇒ judge 8B **đủ tin** để dùng làm bộ lọc tự động hạng nhất,
> nhưng vẫn cần human-in-the-loop cho ca thiếu-chi-tiết (qid 29). **(2)** Position bias chỉ 10%
> (< 30%) ⇒ judge khá ổn định; **swap-and-average vẫn hữu ích** vì chính nó phát hiện và trung
> hoà được ca qid 21 (P1/P2 mâu thuẫn) thành "tie" thay vì kết luận sai. **(3)** Metric
> verbosity 1.0 không kết luận được do confound với gold — bài học: thiết kế cặp so sánh phải
> tách biến độ dài khỏi độ đúng. **(4)** Production: dùng judge làm **gate hạng 1** (chặn/î
> chấp nhận nhanh), route các câu điểm *biên* (0.4–0.6) sang reviewer người; chạy swap-and-average
> để khử position bias; và định kỳ tái-calibrate κ trên mẫu human mới khi đổi judge model.
