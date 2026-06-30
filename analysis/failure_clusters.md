# Failure Cluster Analysis — Phase A

**Sinh viên:** Nguyen Nhat Quang - 2A202600813
**Ngày:** 2026-06-30
**Eval:** RAGAS offline token-overlap proxy (`m4_eval.offline_eval`) trên 50 answer/context thật
— xem ghi chú cuối file về lý do không dùng RAGAS-LLM trên Groq.

---

## 1. Aggregate RAGAS Scores theo Distribution

| Metric | factual | multi_hop | adversarial |
|---|---|---|---|
| faithfulness | 0.824 | 0.704 | 0.835 |
| answer_relevancy | 0.557 | 0.578 | 0.537 |
| context_precision | 0.917 | 0.900 | 0.700 |
| context_recall | 0.869 | 0.707 | 0.551 |
| **avg_score** | **0.792** | **0.722** | **0.656** |

---

## 2. Bottom 10 Questions

| Rank | Distribution | Question | avg_score | worst_metric |
|---|---|---|---|---|
| 1 | multi_hop | Nhân viên Manager có thâm niên 12 năm: tổng phụ cấp + ngày phép? | 0.353 | faithfulness |
| 2 | adversarial | Bao lâu phải đổi mật khẩu một lần? | 0.367 | answer_relevancy |
| 3 | multi_hop | So sánh yêu cầu mật khẩu giữa policy v1.0 và v2.0 | 0.413 | answer_relevancy |
| 4 | factual | Thông tin lương thuộc cấp độ phân loại dữ liệu nào? | 0.420 | faithfulness |
| 5 | adversarial | Nhân viên Manager có thể dùng VPN cá nhân (NordVPN)? | 0.502 | answer_relevancy |
| 6 | factual | Nghỉ phép không lương 20 ngày cần ai phê duyệt? | 0.528 | answer_relevancy |
| 7 | factual | Nhân viên được nghỉ bao nhiêu ngày khi cha hoặc mẹ mất? | 0.539 | answer_relevancy |
| 8 | adversarial | Có cần kích hoạt xác thực đa yếu tố (MFA) không? | 0.586 | context_precision |
| 9 | adversarial | Nhân viên thử việc có được hưởng bảo hiểm sức khỏe? | 0.613 | context_precision |
| 10 | adversarial | Nhân viên được nghỉ bao nhiêu ngày phép năm? | 0.632 | context_recall |

→ 5/10 câu tệ nhất thuộc **adversarial** (chỉ chiếm 10/50 = 20% test set) ⇒ adversarial bị
"đánh trúng" nhiều hơn tỉ lệ.

---

## 3. Failure Cluster Matrix

*(Mỗi ô = số câu có worst_metric = row, thuộc distribution = col)*

| worst_metric | factual | multi_hop | adversarial | Total |
|---|---|---|---|---|
| faithfulness | 2 | 7 | 0 | 9 |
| answer_relevancy | 13 | 9 | 3 | 25 |
| context_precision | 3 | 1 | 2 | 6 |
| context_recall | 2 | 3 | 5 | 10 |
| **Total** | **20** | **20** | **10** | **50** |

---

## 4. Dominant Failure Analysis

**Dominant distribution:** factual (theo *số lần* là worst — vì factual có 20 câu, nhóm lớn nhất)
**Dominant metric:** answer_relevancy (25/50 câu có đây là metric yếu nhất)

**Lý do phân tích:**

> `answer_relevancy` thấp đồng đều (0.54–0.58) trên **mọi** distribution và là worst-metric của
> 25/50 câu — đây mới là điểm yếu hệ thống thật sự. Nguyên nhân: model sinh câu trả lời **rất
> ngắn/cô đọng** (vd "3 ngày làm việc") trong khi proxy answer_relevancy đo overlap token giữa
> *câu hỏi* và *câu trả lời*; câu trả lời cộc lốc ít lặp lại từ khoá của câu hỏi nên bị chấm
> thấp. `faithfulness` lại cao ở factual/adversarial (0.82–0.84) ⇒ model **không bịa**, bám
> context tốt. Về retrieval: `context_recall`/`context_precision` của **adversarial** tụt mạnh
> (0.55 / 0.70) vì nhóm này gài bẫy version-conflict (v2023 vs v2024, password v1.0 vs v2.0) —
> retriever kéo về cả chunk cũ lẫn mới nên nhiễu/thiếu đúng bản hiện hành.

---

## 5. Suggested Fixes

| Metric yếu | Root cause | Suggested fix |
|---|---|---|
| answer_relevancy | Câu trả lời quá cộc lốc, ít bám từ khoá câu hỏi | Prompt yêu cầu trả lời thành câu đầy đủ, nhắc lại chủ thể câu hỏi; eval bằng RAGAS-LLM thật thay proxy lexical |
| context_recall | Thiếu chunk bản hiện hành (đặc biệt adversarial) | BM25 + query expansion, tăng candidate set, ưu tiên metadata version mới nhất |
| context_precision | Lẫn chunk cũ/superseded (version conflict) | Rerank mạnh hơn + metadata filter theo version (chỉ giữ v2024 / v2.0) |
| faithfulness | Multi-hop tổng hợp số liệu dễ sai 1 mắt xích | Buộc trích dẫn context theo từng bước, hạ temperature, self-check facts |

---

## 6. Nhận xét về Adversarial Distribution

> **adversarial avg = 0.656 < factual avg = 0.792 < multi_hop 0.722** — pipeline đúng là "yếu
> nhất" trên nhóm gài bẫy, đáp ứng kỳ vọng bonus Phase A. Cụ thể adversarial bị kéo xuống bởi
> **context_recall 0.551 và context_precision 0.700** (thấp nhất toàn corpus): các câu cài
> version-conflict (nghỉ phép v2023=12 ngày vs v2024=15 ngày, mật khẩu v1.0 vs v2.0, VPN cá
> nhân) khiến retriever lẫn lộn bản cũ/mới. 5/10 câu trong bottom-10 là adversarial, gồm chính
> các câu version-trap (rank 2,5,10). Faithfulness của adversarial vẫn cao (0.835) ⇒ model
> không hallucinate, vấn đề nằm ở **retrieval kéo nhầm tài liệu đã hết hiệu lực**, đúng như
> thiết kế của bộ adversarial.
