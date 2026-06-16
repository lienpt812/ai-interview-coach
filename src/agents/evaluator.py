from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from cv_parser.extractor import parse_json_object
from schemas.evaluation_schema import EvaluationResult
from schemas.question_schema import InterviewQuestion

LLMClient = Callable[[str], str]


def evaluate_answer(
    question: str | InterviewQuestion,
    answer: str,
    target_role: str = "Intern",
    evidence: list[str] | None = None,
    llm_client: LLMClient | None = None,
) -> EvaluationResult:
    if isinstance(question, InterviewQuestion):
        question_text = question.question
        expected_points = question.expected_points
        question_evidence = question.evidence
    else:
        question_text = question
        expected_points = _expected_points_from_question(question_text)
        question_evidence = []

    evidence_used = evidence if evidence is not None else question_evidence

    if llm_client is not None:
        llm_evaluation = _evaluate_answer_with_llm(
            question_text=question_text,
            answer=answer,
            target_role=target_role,
            expected_points=expected_points,
            evidence=evidence_used,
            llm_client=llm_client,
        )
        if llm_evaluation is not None:
            return llm_evaluation

    answer_words = _tokens(answer)
    question_words = _tokens(question_text)
    covered_points = [
        point for point in expected_points if _point_is_covered(point, answer)
    ]
    missing_points = [point for point in expected_points if point not in covered_points]

    accuracy = _score_keyword_overlap(answer_words, question_words)
    if evidence_used:
        accuracy = round((accuracy + _score_evidence_overlap(answer_words, evidence_used)) / 2)
    completeness = int(100 * len(covered_points) / max(1, len(expected_points)))
    clarity = _score_clarity(answer)
    problem_solving = _score_problem_solving(answer)
    overall = round(
        accuracy * 0.40
        + completeness * 0.25
        + clarity * 0.20
        + problem_solving * 0.15
    )

    feedback = _build_feedback(overall, missing_points)
    if evidence_used and _score_evidence_overlap(answer_words, evidence_used) < 30:
        feedback += " Cau tra loi chua bam sat evidence trong CV."
    better_answer = _build_better_answer(question_text, target_role, expected_points)
    confidence = _confidence(overall, evidence_used, answer)

    return EvaluationResult(
        overall_score=overall,
        accuracy=accuracy,
        completeness=completeness,
        clarity=clarity,
        problem_solving=problem_solving,
        feedback=feedback,
        missing_points=missing_points,
        better_answer=better_answer,
        evidence_used=evidence_used,
        confidence=confidence,
    )


def _evaluate_answer_with_llm(
    question_text: str,
    answer: str,
    target_role: str,
    expected_points: list[str],
    evidence: list[str],
    llm_client: LLMClient,
) -> EvaluationResult | None:
    prompt = _build_llm_evaluation_prompt(
        question_text=question_text,
        answer=answer,
        target_role=target_role,
        expected_points=expected_points,
        evidence=evidence,
    )
    try:
        raw_response = llm_client(prompt)
        data = parse_json_object(raw_response)
        return _evaluation_from_llm_payload(data, evidence)
    except Exception:
        return None


def _build_llm_evaluation_prompt(
    question_text: str,
    answer: str,
    target_role: str,
    expected_points: list[str],
    evidence: list[str],
) -> str:
    return f"""You are a strict but helpful technical interviewer for the role: {target_role}.

Evaluate the candidate answer using only the question, expected points, candidate answer, and CV evidence below.

Rubric:
- accuracy: 40% - relevance to the question and factual alignment with CV evidence
- completeness: 25% - coverage of expected points
- clarity: 20% - structure, specificity, and readability
- problem_solving: 15% - reasoning, trade-offs, validation, testing, risks, or requirements

Rules:
- Do not invent experience, tools, companies, or project details not present in the answer/evidence.
- Penalize answers that are generic, too short, or not grounded in the CV evidence.
- Scores must be integers from 0 to 100.
- overall_score should follow the rubric weights.
- missing_points should contain concrete expected points or evidence gaps.
- better_answer should be a concise improved answer the candidate could give.
- Return only valid JSON.

JSON schema:
{{
  "accuracy": 0,
  "completeness": 0,
  "clarity": 0,
  "problem_solving": 0,
  "overall_score": 0,
  "feedback": "",
  "missing_points": [],
  "better_answer": "",
  "confidence": "low|medium|high"
}}

Question:
{question_text}

Expected points:
{json.dumps(expected_points, ensure_ascii=False)}

CV evidence:
{json.dumps(evidence, ensure_ascii=False)}

Candidate answer:
{answer}
"""


def _evaluation_from_llm_payload(data: dict[str, Any], evidence: list[str]) -> EvaluationResult:
    accuracy = _score_from_payload(data, "accuracy")
    completeness = _score_from_payload(data, "completeness")
    clarity = _score_from_payload(data, "clarity")
    problem_solving = _score_from_payload(data, "problem_solving")
    overall = data.get("overall_score")
    if not isinstance(overall, int | float):
        overall = round(
            accuracy * 0.40
            + completeness * 0.25
            + clarity * 0.20
            + problem_solving * 0.15
        )

    missing_points = data.get("missing_points", [])
    if not isinstance(missing_points, list):
        missing_points = []

    confidence = str(data.get("confidence") or "medium").lower()
    if confidence not in {"low", "medium", "high"}:
        confidence = "medium"

    return EvaluationResult(
        overall_score=int(overall),
        accuracy=accuracy,
        completeness=completeness,
        clarity=clarity,
        problem_solving=problem_solving,
        feedback=str(data.get("feedback") or ""),
        missing_points=[str(point) for point in missing_points],
        better_answer=str(data.get("better_answer") or ""),
        evidence_used=evidence,
        confidence=confidence,
    )


def _score_from_payload(data: dict[str, Any], key: str) -> int:
    value = data.get(key, 0)
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return 0


def _expected_points_from_question(question: str) -> list[str]:
    lowered = question.lower()
    if "project" in lowered:
        return ["Project goal", "Your responsibility", "Technical design", "Result"]
    if "scale" in lowered:
        return ["Bottleneck", "Monitoring", "Caching or async", "Trade-off"]
    return ["Main idea", "Concrete example", "Trade-off", "Connection to role"]


def _point_is_covered(point: str, answer: str) -> bool:
    point_tokens = set(_tokens(point)) | set(_synonyms_for_point(point))
    answer_tokens = set(_tokens(answer))
    if not point_tokens:
        return False
    return bool(point_tokens & answer_tokens)


def _synonyms_for_point(point: str) -> list[str]:
    lowered = point.lower()
    synonyms: list[str] = []
    if "goal" in lowered:
        synonyms.extend(["goal", "muc", "tieu", "purpose"])
    if "responsibility" in lowered:
        synonyms.extend(["responsibility", "role", "vai", "tro", "phu", "trach"])
    if "technical design" in lowered:
        synonyms.extend(["design", "architecture", "backend", "thiet", "ke"])
    if "example" in lowered:
        synonyms.extend(["example", "vi", "du"])
    if "trade" in lowered or "limitation" in lowered:
        synonyms.extend(["trade-off", "tradeoff", "risk", "rui", "ro", "han", "che"])
    if "connect" in lowered:
        synonyms.extend(["role", "vi", "tri", "intern"])
    if "clarify" in lowered or "requirements" in lowered:
        synonyms.extend(["requirement", "requirements", "yeu", "cau", "lam", "ro"])
    if "validate" in lowered:
        synonyms.extend(["validate", "test", "kiem", "thu"])
    return synonyms


def _score_keyword_overlap(answer_words: list[str], question_words: list[str]) -> int:
    if not answer_words:
        return 0
    overlap = len(set(answer_words) & set(question_words))
    base = min(70, 20 + overlap * 10)
    if len(answer_words) >= 40:
        base += 20
    elif len(answer_words) >= 20:
        base += 10
    return min(100, base)


def _score_evidence_overlap(answer_words: list[str], evidence: list[str]) -> int:
    evidence_words = set(_tokens(" ".join(evidence)))
    if not answer_words or not evidence_words:
        return 0
    overlap = len(set(answer_words) & evidence_words)
    return min(100, overlap * 12)


def _score_clarity(answer: str) -> int:
    words = answer.split()
    if not words:
        return 0
    score = 55
    if len(words) >= 30:
        score += 20
    if any(marker in answer.lower() for marker in ["first", "second", "then", "because", "vi", "sau do"]):
        score += 15
    if len(answer) < 800:
        score += 10
    return min(100, score)


def _score_problem_solving(answer: str) -> int:
    lowered = answer.lower()
    score = 40
    for marker in ["trade-off", "monitor", "metric", "test", "validate", "user", "requirement", "risk"]:
        if marker in lowered:
            score += 10
    return min(100, score)


def _build_feedback(score: int, missing_points: list[str]) -> str:
    if score >= 85:
        return "Cau tra loi tot, co cau truc va cham dung nhieu y quan trong."
    if score >= 70:
        return "Cau tra loi dung huong nhung can bo sung them vi du va chi tiet ky thuat."
    if missing_points:
        return "Cau tra loi con thieu cac y quan trong: " + ", ".join(missing_points[:3])
    return "Cau tra loi con ngan hoac chua lien quan ro den cau hoi."


def _build_better_answer(question: str, target_role: str, expected_points: list[str]) -> str:
    points = "; ".join(expected_points[:4])
    return (
        f"Voi cau hoi '{question}', mot cau tra loi tot cho {target_role} nen neu: "
        f"{points}; kem vi du cu the va ket qua do duoc."
    )


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9+#.]+", text.lower())


def _confidence(score: int, evidence: list[str], answer: str) -> str:
    if not answer.strip():
        return "low"
    if evidence and score >= 75:
        return "high"
    if score >= 50:
        return "medium"
    return "low"
