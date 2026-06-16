from __future__ import annotations

import argparse
import json
from pathlib import Path

from agents.evaluator import evaluate_answer
from agents.interviewer.followup_agent import generate_followup
from agents.interviewer.question_generator import generate_hybrid_questions, generate_questions
from agents.workflow import run_demo_flow
from cv_parser.cv_parser import parse_cv_file
from llm_client import build_llm_client
from rag.retriever import index_cv_file, retrieve_context
from session_manager import (
    answer_session_question,
    approve_cv_review,
    complete_session,
    create_interview_session,
    review_cv_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse a CV or retrieve RAG context.")
    parser.add_argument("file_path", nargs="?", help="Path to a PDF, DOCX, or TXT CV file.")
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print indented JSON for easier reading.",
    )
    parser.add_argument(
        "--query",
        help="Index the CV and retrieve relevant context for this query.",
    )
    parser.add_argument(
        "--questions",
        action="store_true",
        help="Generate interview questions from the CV.",
    )
    parser.add_argument(
        "--target-role",
        help="Target role for question generation, evaluation, or demo flow.",
    )
    parser.add_argument(
        "--question-text",
        help="Question text to evaluate a provided answer.",
    )
    parser.add_argument(
        "--answer",
        help="Candidate answer to evaluate. Use with --question-text.",
    )
    parser.add_argument(
        "--followup",
        action="store_true",
        help="Generate a follow-up question. Use with --question-text and --answer.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a complete demo flow: parse CV, analyze, ask, evaluate, report.",
    )
    parser.add_argument(
        "--review-cv",
        action="store_true",
        help="Show CV profile for user review before starting an interview.",
    )
    parser.add_argument(
        "--create-session",
        action="store_true",
        help="Create an interview session in pending_review status.",
    )
    parser.add_argument(
        "--approve-review",
        action="store_true",
        help="Approve CV review and generate hybrid RAG/LLM grounded questions.",
    )
    parser.add_argument(
        "--session-id",
        help="Interview session id for approve, answer, or complete operations.",
    )
    parser.add_argument(
        "--answer-session",
        action="store_true",
        help="Add an answer to a session question and evaluate it.",
    )
    parser.add_argument(
        "--question-index",
        type=int,
        default=0,
        help="Question index for --answer-session.",
    )
    parser.add_argument(
        "--question-count",
        type=int,
        default=5,
        help="Number of interview questions to generate for --approve-review.",
    )
    parser.add_argument(
        "--complete-session",
        action="store_true",
        help="Complete a session and generate final report.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use an LLM API for CV extraction. Offline rule-based mode is default.",
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai"],
        default="gemini",
        help="LLM provider to use with --use-llm.",
    )
    parser.add_argument(
        "--model",
        help="LLM model name to use with --use-llm.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve when --query is provided.",
    )
    args = parser.parse_args()
    llm_client = build_llm_client(args.provider, args.model) if args.use_llm else None

    if args.complete_session:
        _require(args.session_id, "--session-id is required for --complete-session.")
        session = complete_session(args.session_id)
        print(json.dumps(session.model_dump(), ensure_ascii=False, indent=2))
        return

    if args.answer_session:
        _require(args.session_id, "--session-id is required for --answer-session.")
        _require(args.answer, "--answer is required for --answer-session.")
        session = answer_session_question(
            session_id=args.session_id,
            question_index=args.question_index,
            answer=args.answer,
            llm_client=llm_client,
        )
        print(json.dumps(session.model_dump(), ensure_ascii=False, indent=2))
        return

    _require(args.file_path, "file_path is required for this command.")

    if args.query:
        cv_path = Path(args.file_path)
        cv_id = cv_path.stem
        index_cv_file(cv_path, cv_id=cv_id)
        contexts = retrieve_context(args.query, top_k=args.top_k, cv_id=cv_id)
        print(json.dumps({"cv_id": cv_id, "contexts": contexts}, ensure_ascii=False, indent=2))
        return

    if args.review_cv:
        review = review_cv_file(Path(args.file_path), llm_client=llm_client)
        print(json.dumps(review.model_dump(), ensure_ascii=False, indent=2))
        return

    if args.create_session:
        session = create_interview_session(
            Path(args.file_path),
            target_role=args.target_role,
            llm_client=llm_client,
        )
        print(json.dumps(session.model_dump(), ensure_ascii=False, indent=2))
        return

    if args.approve_review:
        _require(args.session_id, "--session-id is required for --approve-review.")
        session = approve_cv_review(
            session_id=args.session_id,
            file_path=Path(args.file_path),
            count=args.question_count,
            llm_client=llm_client,
        )
        print(json.dumps(session.model_dump(), ensure_ascii=False, indent=2))
        return

    if args.demo:
        result = run_demo_flow(Path(args.file_path), target_role=args.target_role)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    profile = parse_cv_file(Path(args.file_path), llm_client=llm_client)

    if args.questions:
        cv_path = Path(args.file_path)
        cv_id = cv_path.stem
        index_cv_file(cv_path, cv_id=cv_id)
        questions = generate_hybrid_questions(
            profile,
            cv_id=cv_id,
            target_role=args.target_role,
            count=args.question_count,
            llm_client=llm_client,
        )
        print(
            json.dumps(
                {"questions": [question.model_dump() for question in questions]},
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.question_text and args.answer:
        questions = generate_questions(profile, target_role=args.target_role, count=1)
        question = questions[0].model_copy(update={"question": args.question_text})
        if args.followup:
            followup = generate_followup(question, args.answer)
            print(json.dumps(followup.model_dump(), ensure_ascii=False, indent=2))
            return

        evaluation = evaluate_answer(
            question,
            args.answer,
            target_role=args.target_role or "Intern",
            llm_client=llm_client,
        )
        print(json.dumps(evaluation.model_dump(), ensure_ascii=False, indent=2))
        return

    indent = 2 if args.pretty else None
    print(json.dumps(profile.model_dump(), ensure_ascii=False, indent=indent))


def _require(value: object, message: str) -> None:
    if not value:
        raise SystemExit(message)


if __name__ == "__main__":
    main()
