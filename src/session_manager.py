from __future__ import annotations

import json
import uuid
from pathlib import Path

from agents.coach import generate_final_report
from agents.evaluator import evaluate_answer
from agents.interviewer.followup_agent import generate_followup
from agents.interviewer.question_generator import generate_hybrid_questions
from cv_parser.cv_parser import parse_cv_file
from llm_client import LLMClient
from rag.retriever import AnyVectorStore, index_cv_file
from schemas.evaluation_schema import InterviewTurn
from schemas.question_schema import InterviewQuestion
from schemas.session_schema import CVReview, InterviewSession


DEFAULT_SESSION_DIR = Path("data/sessions")


def create_interview_session(
    file_path: str | Path,
    target_role: str | None = None,
    llm_client: LLMClient | None = None,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> InterviewSession:
    path = Path(file_path)
    cv_id = path.stem
    profile = parse_cv_file(path, llm_client=llm_client)
    role = target_role or (profile.target_roles[0] if profile.target_roles else "Intern")
    session = InterviewSession(
        session_id=str(uuid.uuid4()),
        cv_id=cv_id,
        target_role=role,
        status="pending_review",
        cv_profile=profile,
        cv_review=CVReview(
            needs_user_review=True,
            review_notes=_build_review_notes(profile),
            profile=profile,
        ),
    )
    save_session(session, session_dir=session_dir)
    return session


def approve_cv_review(
    session_id: str,
    file_path: str | Path,
    count: int = 5,
    interview_mode: str = "fixed",
    llm_client: LLMClient | None = None,
    store: AnyVectorStore | None = None,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> InterviewSession:
    session = load_session(session_id, session_dir=session_dir)
    index_cv_file(file_path, cv_id=session.cv_id, store=store)
    question_count = 1 if interview_mode == "conversation" else count
    questions = generate_hybrid_questions(
        cv_profile=session.cv_profile,
        cv_id=session.cv_id,
        target_role=session.target_role,
        count=question_count,
        store=store,
        llm_client=llm_client,
    )
    session.status = "ready"
    session.interview_mode = "conversation" if interview_mode == "conversation" else "fixed"
    session.cv_review.needs_user_review = False
    session.questions = questions
    session.touch()
    save_session(session, session_dir=session_dir)
    return session


def answer_session_question(
    session_id: str,
    question_index: int,
    answer: str,
    generate_next: bool = True,
    llm_client: LLMClient | None = None,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> InterviewSession:
    session = load_session(session_id, session_dir=session_dir)
    if question_index < 0 or question_index >= len(session.questions):
        raise IndexError("question_index is out of range.")

    question = session.questions[question_index]
    evaluation = evaluate_answer(
        question,
        answer,
        target_role=session.target_role,
        evidence=question.evidence,
        llm_client=llm_client,
    )
    session.status = "in_progress"
    session.interview_history.append(
        InterviewTurn(
            question=question.question,
            answer=answer,
            score=evaluation.overall_score,
            feedback=evaluation.feedback,
            question_type=question.question_type,
            difficulty=question.difficulty,
            evidence=question.evidence,
        )
    )
    if generate_next and session.interview_mode == "conversation":
        next_question = _build_conversation_followup(session, question, answer)
        session.questions.append(next_question)
    session.touch()
    save_session(session, session_dir=session_dir)
    return session


def _build_conversation_followup(
    session: InterviewSession,
    question: InterviewQuestion,
    answer: str,
) -> InterviewQuestion:
    followup = generate_followup(question, answer)
    return InterviewQuestion(
        question=followup.follow_up_question,
        question_type="follow_up",
        difficulty=followup.difficulty,
        expected_points=[
            "Clarify previous answer",
            "Give concrete example",
            "Connect to CV evidence",
            "Explain trade-off or result",
        ],
        evidence=question.evidence,
        evidence_query=question.evidence_query,
    )


def complete_session(
    session_id: str,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> InterviewSession:
    session = load_session(session_id, session_dir=session_dir)
    session.final_report = generate_final_report(
        session.cv_profile,
        session.interview_history,
    )
    session.status = "completed"
    session.touch()
    save_session(session, session_dir=session_dir)
    return session


def save_session(
    session: InterviewSession,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> Path:
    directory = Path(session_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{session.session_id}.json"
    path.write_text(
        json.dumps(session.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def load_session(
    session_id: str,
    session_dir: str | Path = DEFAULT_SESSION_DIR,
) -> InterviewSession:
    path = Path(session_dir) / f"{session_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return InterviewSession.model_validate(data)


def review_cv_file(
    file_path: str | Path,
    llm_client: LLMClient | None = None,
) -> CVReview:
    profile = parse_cv_file(file_path, llm_client=llm_client)
    return CVReview(
        needs_user_review=True,
        review_notes=_build_review_notes(profile),
        profile=profile,
    )


def _build_review_notes(profile) -> list[str]:
    notes: list[str] = []
    if not profile.skills:
        notes.append("Can xac nhan lai skills vi he thong chua tim thay ky nang ro rang.")
    if not profile.projects:
        notes.append("Can xac nhan lai projects vi he thong chua tim thay project ro rang.")
    if not profile.education:
        notes.append("Can xac nhan lai education vi truong nay dang trong.")
    if not profile.target_roles:
        notes.append("Can chon target_role truoc khi bat dau interview.")
    if not notes:
        notes.append("Hay review CV profile truoc khi approve de sinh cau hoi phong van.")
    return notes
