from __future__ import annotations

"""Phase B: LLM-as-Judge — pairwise, swap-and-average, Cohen κ, bias analysis."""

import json
import os
import sys
from dataclasses import asdict, dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY, JUDGE_MODEL, HUMAN_LABELS_PATH, TEST_SET_PATH


@dataclass
class JudgeResult:
    question: str
    answer_a: str
    answer_b: str
    winner_pass1: str       # "A" | "B" | "tie"  (original order)
    winner_pass2: str       # "A" | "B" | "tie"  (after swap, ALREADY converted back)
    final_winner: str       # consensus after swap-and-average
    reasoning_pass1: str
    reasoning_pass2: str
    position_consistent: bool  # True if both passes agree on same answer
    scores_pass1: dict = field(default_factory=dict)  # {"A": float, "B": float}
    scores_pass2: dict = field(default_factory=dict)


# ─── Task 5: Pairwise Judge ───────────────────────────────────────────────────

def pairwise_judge(question: str, answer_a: str, answer_b: str) -> dict:
    """Task 5: Gọi LLM để chọn answer tốt hơn (A hoặc B) theo 3 tiêu chí.

    Tiêu chí đánh giá:
        - Độ chính xác (accuracy): có khớp với thực tế chính sách không?
        - Độ đầy đủ (completeness): có trả lời đủ câu hỏi không?
        - Tính súc tích (conciseness): có thừa / thiếu thông tin không?

    Returns:
        {"winner": "A"|"B"|"tie", "reasoning": str, "scores": {"A": float, "B": float}}
    """
    PROMPT_TEMPLATE = '''Bạn là một expert đánh giá chất lượng câu trả lời RAG.

Câu hỏi: {question}

Answer A:
{answer_a}

Answer B:
{answer_b}

Đánh giá dựa trên 3 tiêu chí: độ chính xác (accuracy), đầy đủ (completeness),
súc tích (conciseness). Câu trả lời đúng sự thật và súc tích thắng câu dài dòng
nhưng sai. Trả lời JSON (chỉ JSON, không text khác):
{{"winner": "A" hoặc "B" hoặc "tie", "reasoning": "giải thích ngắn gọn", "scores": {{"A": 0.0-1.0, "B": 0.0-1.0}}}}
'''

    try:
        from openai import OpenAI

        client = OpenAI()
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": "Bạn là expert đánh giá RAG. Chỉ trả lời JSON."},
                {"role": "user",   "content": PROMPT_TEMPLATE.format(
                    question=question, answer_a=answer_a, answer_b=answer_b)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return _parse_judge_json(resp.choices[0].message.content)
    except Exception as exc:  # network / parse / API failure → safe neutral verdict
        print(f"  ⚠️  pairwise_judge failed: {exc}")
        return {"winner": "tie", "reasoning": f"judge error: {exc}",
                "scores": {"A": 0.0, "B": 0.0}}


def _parse_judge_json(content: str) -> dict:
    """Parse the judge's JSON response defensively (strip ```json fences, clamp)."""
    text = (content or "").strip()
    if text.startswith("```"):
        # remove an opening fence like ```json and the trailing ```
        text = text.split("\n", 1)[-1] if "\n" in text else text
        text = text.rsplit("```", 1)[0].strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"winner": "tie", "reasoning": "unparseable judge output",
                "scores": {"A": 0.0, "B": 0.0}}

    winner = str(data.get("winner", "tie")).strip().upper()
    if winner not in {"A", "B"}:
        winner = "tie"
    raw_scores = data.get("scores", {}) or {}

    def clamp(v) -> float:
        try:
            return max(0.0, min(1.0, float(v)))
        except (TypeError, ValueError):
            return 0.0

    scores = {"A": clamp(raw_scores.get("A", 0.0)), "B": clamp(raw_scores.get("B", 0.0))}
    return {"winner": winner, "reasoning": str(data.get("reasoning", "")), "scores": scores}


# ─── Task 6: Swap-and-Average ─────────────────────────────────────────────────

def swap_and_average(question: str, answer_a: str, answer_b: str) -> JudgeResult:
    """Task 6: Chạy pairwise 2 lần (hoán đổi thứ tự), lấy kết quả nhất quán.

    Lý do: LLM thường có position bias (ưu tiên answer xuất hiện trước).
    Bằng cách swap, ta phát hiện và giảm bias này.

    Logic:
        Pass 1: judge(q, A, B) → winner_1 (trong không gian A/B)
        Pass 2: judge(q, B, A) → winner_2_raw (trong không gian B/A)
        Convert: nếu winner_2_raw="A" thì thực ra là B (vì đã swap)
        Final:   nếu winner_1 == winner_2 → final = winner_1
                 nếu khác nhau → final = "tie"
    """
    pass1 = pairwise_judge(question, answer_a, answer_b)
    pass2_raw = pairwise_judge(question, answer_b, answer_a)  # SWAP!

    # Convert pass2 back to original A/B space
    swap_map = {"A": "B", "B": "A", "tie": "tie"}
    winner_pass2 = swap_map[pass2_raw["winner"]]

    # Average: consensus only if both agree
    if pass1["winner"] == winner_pass2:
        final = pass1["winner"]
    else:
        final = "tie"  # disagreement = inconclusive

    position_consistent = (pass1["winner"] == winner_pass2)

    return JudgeResult(
        question=question, answer_a=answer_a, answer_b=answer_b,
        winner_pass1=pass1["winner"], winner_pass2=winner_pass2,
        final_winner=final,
        reasoning_pass1=pass1["reasoning"], reasoning_pass2=pass2_raw["reasoning"],
        position_consistent=position_consistent,
        scores_pass1=pass1["scores"],
        # swap pass2 scores back into original A/B space
        scores_pass2={"A": pass2_raw["scores"]["B"], "B": pass2_raw["scores"]["A"]},
    )


# ─── Task 7: Cohen's κ ────────────────────────────────────────────────────────

def cohen_kappa(judge_labels: list[int], human_labels: list[int]) -> float:
    """Task 7: Tính Cohen's κ giữa LLM judge và human labels.

    Args:
        judge_labels:  nhãn từ LLM judge (0 = bad answer, 1 = good answer)
        human_labels:  nhãn từ human_labels_10q.json

    Returns:
        κ ∈ [-1, 1]
        Thang đo Landis-Koch: <0=poor, 0-0.2=slight, 0.2-0.4=fair,
                               0.4-0.6=moderate, 0.6-0.8=substantial, 0.8-1=almost perfect

    Gợi ý A — dùng scikit-learn:
        from sklearn.metrics import cohen_kappa_score
        return cohen_kappa_score(human_labels, judge_labels)

    Gợi ý B — tính tay:
        n = len(judge_labels)
        p_o = sum(j == h for j, h in zip(judge_labels, human_labels)) / n
        p_e = (judge_labels.count(1)/n * human_labels.count(1)/n +
               judge_labels.count(0)/n * human_labels.count(0)/n)
        κ = (p_o - p_e) / (1 - p_e) if p_e != 1 else 0
        return κ
    """
    n = len(judge_labels)
    if n == 0 or n != len(human_labels):
        return 0.0
    try:
        from sklearn.metrics import cohen_kappa_score
        # Force the 2-class label space so degenerate cases (all-1 or all-0)
        # are scored consistently rather than raising / returning nan.
        kappa = cohen_kappa_score(human_labels, judge_labels, labels=[0, 1])
        if kappa != kappa:  # nan guard
            return 0.0
        return float(kappa)
    except ImportError:
        p_o = sum(j == h for j, h in zip(judge_labels, human_labels)) / n
        p_e = (judge_labels.count(1) / n * human_labels.count(1) / n +
               judge_labels.count(0) / n * human_labels.count(0) / n)
        return (p_o - p_e) / (1 - p_e) if p_e != 1 else 0.0


# ─── Task 8: Bias Report ──────────────────────────────────────────────────────

def bias_report(judge_results: list[JudgeResult]) -> dict:
    """Task 8: Đo lường position bias và verbosity bias.

    Position bias: LLM chọn answer theo vị trí (A hay B) thay vì chất lượng.
        → Đo bằng % cases where position_consistent = False

    Verbosity bias: LLM ưu tiên answer dài hơn dù không chính xác hơn.
        → Đo bằng: trong các case A thắng, A có dài hơn B không? Tương tự cho B.

    Returns:
        {
          "total_judged": int,
          "position_bias_rate": float,        # 0-1, cao = bias nhiều
          "position_bias_count": int,
          "verbosity_bias": float,            # 0-1, > 0.6 = đáng lo ngại
          "verbosity_details": {
            "a_wins_a_longer": int,           # A thắng VÀ A dài hơn
            "b_wins_b_longer": int,           # B thắng VÀ B dài hơn
            "total_decisive": int,            # tổng case có winner rõ ràng
          },
          "interpretation": str,
        }
    """
    total = len(judge_results)
    if total == 0:
        return {
            "total_judged": 0, "position_bias_rate": 0.0, "position_bias_count": 0,
            "verbosity_bias": 0.0,
            "verbosity_details": {"a_wins_a_longer": 0, "b_wins_b_longer": 0,
                                  "total_decisive": 0},
            "interpretation": "Chưa có dữ liệu để đánh giá bias.",
        }

    position_bias_count = sum(1 for r in judge_results if not r.position_consistent)
    position_bias_rate  = position_bias_count / total

    a_wins_a_longer = sum(
        1 for r in judge_results
        if r.final_winner == "A" and len(r.answer_a) > len(r.answer_b)
    )
    b_wins_b_longer = sum(
        1 for r in judge_results
        if r.final_winner == "B" and len(r.answer_b) > len(r.answer_a)
    )
    decisive = sum(1 for r in judge_results if r.final_winner != "tie")
    verbosity_bias = (a_wins_a_longer + b_wins_b_longer) / decisive if decisive > 0 else 0.0

    interpretation = ("Position bias cao — nên dùng swap-and-average."
                      if position_bias_rate > 0.3 else "Position bias thấp — judge ổn định.")
    return {
        "total_judged": total, "position_bias_rate": round(position_bias_rate, 3),
        "position_bias_count": position_bias_count,
        "verbosity_bias": round(verbosity_bias, 3),
        "verbosity_details": {"a_wins_a_longer": a_wins_a_longer,
                              "b_wins_b_longer": b_wins_b_longer,
                              "total_decisive": decisive},
        "interpretation": interpretation,
    }


# ─── Judge-labeling helper ────────────────────────────────────────────────────

GOOD_ANSWER_THRESHOLD = 0.5


def model_answer_score(jr: JudgeResult) -> float:
    """Averaged absolute quality score the judge gave the model answer (slot A),
    across both swap passes (already mapped back to original A/B space)."""
    return (jr.scores_pass1.get("A", 0.0) + jr.scores_pass2.get("A", 0.0)) / 2


def label_answers_vs_ground_truth(human_data: list[dict],
                                   ground_truths: dict[int, str],
                                   threshold: float = GOOD_ANSWER_THRESHOLD
                                   ) -> tuple[list[int], list[JudgeResult]]:
    """Run swap-and-average judge on each human-labeled question.

    The judge scores the model_answer (slot A) against the ground_truth (slot B)
    drawn from test_set_50q.json. We label the model answer GOOD (1) when its
    averaged absolute quality score >= threshold, else BAD (0). Scoring the model
    answer directly (rather than just who "wins") is what lets the judge agree
    with the human good/bad labels — the gold reference almost always wins the
    pairwise comparison, so winner alone is not a usable correctness signal.
    The raw scores are kept on each JudgeResult so the threshold can be retuned
    offline without re-calling the LLM.
    """
    judge_labels: list[int] = []
    judge_results: list[JudgeResult] = []
    for item in human_data:
        qid = item["question_id"]
        gt = ground_truths.get(qid, "")
        jr = swap_and_average(item["question"], item["model_answer"], gt)  # A=model, B=gold
        judge_results.append(jr)
        judge_labels.append(1 if model_answer_score(jr) >= threshold else 0)
    return judge_labels, judge_results


def save_phase_b_report(judge_results: list[JudgeResult], judge_labels: list[int],
                        human_labels: list[int], kappa: float, bias: dict,
                        path: str = "reports/judge_results.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    report = {
        "judge_model": JUDGE_MODEL,
        "num_judged": len(judge_results),
        "cohen_kappa": round(kappa, 4),
        "judge_labels": judge_labels,
        "human_labels": human_labels,
        "bias_report": bias,
        "judge_results": [asdict(r) for r in judge_results],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Phase B report saved → {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not OPENAI_API_KEY:
        print("⚠️  OPENAI_API_KEY chưa được cấu hình — judge sẽ trả 'tie' và κ không có ý nghĩa.\n"
              "    Điền OPENAI_API_KEY vào .env rồi chạy lại để sinh report thật.")

    # --- Demo pairwise + swap ---
    q   = "Nhân viên được nghỉ bao nhiêu ngày phép năm?"
    a_a = "Nhân viên được nghỉ 15 ngày phép năm theo chính sách v2024 hiện hành."
    a_b = "Theo quy định, nhân viên có 12 ngày phép hàng năm."

    print("Running swap-and-average judge (demo)...")
    demo = swap_and_average(q, a_a, a_b)
    print(f"  Pass 1 winner: {demo.winner_pass1}")
    print(f"  Pass 2 winner: {demo.winner_pass2}")
    print(f"  Final:         {demo.final_winner}")
    print(f"  Position consistent: {demo.position_consistent}")

    # --- Real judge run on the 10 human-labeled questions ---
    with open(HUMAN_LABELS_PATH, encoding="utf-8") as f:
        human_data = json.load(f)
    human_labels = [item["human_label"] for item in human_data]
    print(f"\nHuman labels loaded: {len(human_labels)} questions")

    with open(TEST_SET_PATH, encoding="utf-8") as f:
        ground_truths = {item["id"]: item["ground_truth"] for item in json.load(f)}

    print("Judging 10 model answers vs ground truth (swap-and-average)...")
    judge_labels, judge_results = label_answers_vs_ground_truth(human_data, ground_truths)
    print(f"  judge_labels: {judge_labels}")
    print(f"  human_labels: {human_labels}")

    kappa = cohen_kappa(judge_labels, human_labels)
    print(f"Cohen's κ (judge vs human): {kappa:.3f}")

    # --- Bias report over the real judge results ---
    bias = bias_report(judge_results)
    print(f"\nBias report: {bias}")

    save_phase_b_report(judge_results, judge_labels, human_labels, kappa, bias)
