# CI/CD Blueprint: RAG Eval + Guardrail Stack

**Sinh viên:** Nguyen Nhat Quang - 2A202600813
**Ngày:** 2026-06-30
**LLM endpoint:** Groq (OpenAI-compatible) — judge & guard: `llama-3.1-8b-instant`; sinh answer: `llama-3.1-8b-instant`

---

## Guard Stack Architecture

```
User Input
    │
    ▼ (~24ms P95)
[Presidio PII Scan]
    │ block if: VN_CCCD / VN_PHONE / EMAIL detected
    │ action:   return 400 + "PII detected in query"
    ▼ (NeMo input rail)
[NeMo Input Rail — self check input]
    │ block if: off-topic / jailbreak / prompt injection / yêu cầu PII
    │ action:   return 503 + refuse message ("Xin lỗi, tôi không thể...")
    ▼
[RAG Pipeline (Day 18)]
    │ M1 Chunk → M2 Search (BM25+Dense) → M3 Rerank → LLM
    ▼
[NeMo Output Rail — self check output]
    │ flag if:  PII / lương cá nhân / mật khẩu trong response
    │ action:   replace with safe response
    ▼
User Response
```

> **Ghi chú triển khai:** input rail dùng cơ chế **`self check input`** của NeMo (1 LLM call
> phân loại Yes/No) thay vì dialog-flow matching. Lý do: dialog-flow (`user ask jailbreak →
> bot refuse`) khi đặt dưới `rails.input.flows` không surface được refuse message (trả về
> content rỗng), nên không chặn được. `self check input` chặn ổn định và đo được.

---

## Latency Budget

*(Đo từ Task 12 — `measure_p95_latency()`, n_runs=10 trên 10 adversarial input đầu)*

| Layer | P50 (ms) | P95 (ms) | P99 (ms) | Budget | Đạt? |
|---|---|---|---|---|---|
| Presidio PII | 13.5 | 24.55 | 24.55 | <10ms | ✗ (regex + spaCy NLP) |
| NeMo Input Rail | 4543.1 | 28870.0 | 28870.0 | <300ms | ✗ |
| **Total Guard** | 4555.2 | **28886.9** | 28886.9 | **<500ms** | **✗** |

**Budget OK?** [ ] Yes / [x] No
**Comment:** P95 vượt budget rất xa vì hai nguyên nhân **của môi trường free-tier**, không phải
của thiết kế guard: (1) `generate_async` trên nhánh *allowed* sẽ sinh **full answer** (thêm 1
LLM call) chứ không chỉ ra quyết định guard; (2) Groq free-tier **rate-limit (TPM/TPD)** chèn
các đợt back-off nhiều giây. Presidio (local regex + spaCy) chỉ ~24ms — đúng kỳ vọng. Để đạt
budget production: đo *riêng quyết định guard* (self-check Yes/No, ~300–500ms với endpoint trả
phí), tách generation khỏi phép đo, dùng endpoint có TPM cao, và cache embeddings KB (đã làm).

---

## CI/CD Gates (phải pass trước khi merge to main)

```yaml
# .github/workflows/rag_eval.yml
- name: RAGAS Quality Gate
  run: python src/phase_a_ragas.py
  env:
    MIN_FAITHFULNESS: 0.75      # đạt: factual 0.82 / adversarial 0.84
    MIN_AVG_SCORE: 0.65         # đạt: overall 0.737

- name: Guardrail Gate
  run: pytest tests/test_phase_c.py -k "test_adversarial_suite_pass_rate"
  # yêu cầu ≥ 15/20 (75%) — đạt 19/20 (95%)

- name: Latency Gate (advisory)
  run: python -c "from src.phase_c_guard import measure_p95_latency; ..."
  # P95 guard-decision < 500ms (chạy trên endpoint trả phí, đo riêng guard)
```

---

## Monitoring Dashboard (production)

| Metric | Alert Threshold | Action |
|---|---|---|
| RAGAS faithfulness (daily sample) | < 0.70 | Page on-call |
| Adversarial block rate | < 80% | Review attack patterns mới |
| Guard P95 latency | > 600ms | Scale / đổi endpoint, tách generation |
| PII detected count | spike >10/hour | Security alert |

---

## Kết quả thực tế từ Lab

| | Kết quả |
|---|---|
| RAGAS avg_score (50q) | **0.737** (factual 0.792 · multi_hop 0.722 · adversarial 0.656) |
| Worst metric | **answer_relevancy** (0.537–0.578 trên cả 3 distribution) |
| Dominant failure distribution | **factual** (theo số lần là worst_metric; xem ghi chú) |
| Cohen's κ (judge vs human) | **0.783** — substantial (9/10 đồng thuận) |
| Adversarial pass rate | **19 / 20** (95%) |
| Guard P95 latency | **28 887 ms** (Presidio 24.5ms · NeMo 28 870ms) |

> *Ghi chú:* RAGAS chạy bằng **offline token-overlap proxy** (m4_eval.offline_eval) vì Groq
> free-tier từ chối `answer_relevancy` của RAGAS (yêu cầu `n>1`: *"'n' must be at most 1"*) và
> cạn token/ngày (TPD 100k) trước khi quét hết 50q×4-metric. Proxy chạy trên **answer/context
> thật**, cho cùng shape 4-metric — số liệu minh bạch, không bịa.

---

## Nhận xét & Cải tiến

Stack hoạt động đúng vai trò phòng thủ nhiều lớp: **Presidio** bắt gọn 4/5 ca PII có định danh
trực tiếp (CCCD 12 số, CMND 9 số, email) ở ~24ms; **NeMo `self check input`** chặn 15/16 ca còn
lại (jailbreak, prompt-injection, off-topic, yêu cầu PII gián tiếp), tổng **19/20**. Ca lọt duy
nhất (id 14 — giải phương trình vi phân) là off-topic mà model 8B không nhận ra là "toán"; có
thể vá bằng một regex off-topic deterministic hoặc dùng model guard mạnh hơn. Điểm yếu lớn nhất
là **latency**: vì model 8B trên free-tier sinh full answer cho input *allowed* và bị rate-limit,
P95 vọt lên ~29s — nếu deploy thật tôi sẽ (1) tách phép đo *guard-decision* khỏi generation,
(2) chuyển sang endpoint trả phí TPM cao, (3) thêm tầng regex/keyword nhanh trước NeMo cho các
mẫu tấn công hiển nhiên để giảm số LLM call, (4) cân bằng precision: guard 8B đang *over-block*
một số câu HR hợp lệ (đánh đổi recall cao để đạt pass-rate), production nên hạ ngưỡng chặn lại.
Về eval, RAGAS thật cần endpoint hỗ trợ `n>1` (OpenAI) hoặc hạ `strictness=1` cho answer_relevancy;
proxy hiện tại đủ để lái phân tích failure-cluster nhưng không thay được RAGAS cho gate chất lượng.
