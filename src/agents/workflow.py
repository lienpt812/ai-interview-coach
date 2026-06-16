from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.coach import generate_final_report
from agents.cv_analyst import analyze_cv
from agents.evaluator import evaluate_answer
from agents.interviewer.followup_agent import generate_followup
from agents.interviewer.question_generator import generate_questions
from cv_parser.cv_parser import parse_cv_file
from schemas.evaluation_schema import InterviewTurn


def run_demo_flow(file_path: str | Path, target_role: str | None = None) -> dict[str, Any]:
    cv_profile = parse_cv_file(file_path)
    analysis = analyze_cv(cv_profile)
    role = target_role or (cv_profile.target_roles[0] if cv_profile.target_roles else "Intern")
    questions = generate_questions(cv_profile, target_role=role, count=5)

    history: list[InterviewTurn] = []
    followups = []
    for question in questions:
        answer = _demo_answer(question.question, cv_profile.skills)
        evaluation = evaluate_answer(question, answer, target_role=role)
        history.append(
            InterviewTurn(
                question=question.question,
                answer=answer,
                score=evaluation.overall_score,
                feedback=evaluation.feedback,
                question_type=question.question_type,
                difficulty=question.difficulty,
            )
        )
        followups.append(generate_followup(question, answer))

    report = generate_final_report(cv_profile, history)
    return {
        "cv_profile": cv_profile.model_dump(),
        "cv_analysis": analysis,
        "questions": [question.model_dump() for question in questions],
        "followups": [followup.model_dump() for followup in followups],
        "interview_history": [turn.model_dump() for turn in history],
        "final_report": report.model_dump(),
    }


def _demo_answer(question: str, skills: list[str]) -> str:
    skill_text = ", ".join(skills[:3]) if skills else "cac cong nghe phu hop"
    return (
        f"Voi cau hoi nay, em se bat dau bang viec lam ro goal va requirement. "
        f"Sau do em mo ta cach em dung {skill_text}, chia nho task, test ket qua, "
        "validate voi user hoac stakeholder, va neu trade-off ve thoi gian, chat luong va rui ro."
    )
