from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agents.evaluator import evaluate_answer  # noqa: E402
from agents.interviewer.question_generator import generate_hybrid_questions  # noqa: E402
from cv_parser.cv_parser import parse_cv_text  # noqa: E402
from rag.retriever import index_cv_text  # noqa: E402
from rag.vector_store import JsonVectorStore  # noqa: E402


DEFAULT_CSV = ROOT / "data" / "cvs" / "candidate_job_role_dataset.csv"
DEFAULT_OUTPUT = ROOT / "experiments" / "csv_dataset_report.json"
DEFAULT_VECTOR_STORE = ROOT / "data" / "vector_store" / "csv_dataset_chunks.json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test AI Interview Coach pipeline with a CSV dataset."
    )
    parser.add_argument(
        "--csv",
        default=str(DEFAULT_CSV),
        help="CSV dataset path. Supports cv_text/file_path or skills/qualification/job_role columns.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of rows to test.",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=3,
        help="Number of interview questions to generate per row.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="JSON report output path.",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_path = Path(args.output)
    store = JsonVectorStore(DEFAULT_VECTOR_STORE)

    rows = _read_rows(csv_path, args.limit)
    results = []
    for index, row in enumerate(rows, start=1):
        cv_id = str(row.get("candidate_id") or row.get("id") or f"row_{index}")
        expected_role = row.get("job_role") or row.get("target_role") or "Intern"
        expected_skills = _split_csv_list(row.get("skills", ""))
        cv_text = _row_to_cv_text(row)

        profile = parse_cv_text(cv_text)
        index_cv_text(cv_text, cv_id=cv_id, store=store)
        questions = generate_hybrid_questions(
            cv_profile=profile,
            cv_id=cv_id,
            target_role=expected_role,
            count=args.questions,
            store=store,
        )
        demo_answer = _demo_answer(expected_role, expected_skills)
        evaluation = evaluate_answer(
            questions[0] if questions else "Tell me about your experience.",
            demo_answer,
            target_role=expected_role,
        )

        results.append(
            {
                "candidate_id": cv_id,
                "expected_role": expected_role,
                "expected_skills": expected_skills,
                "parsed_skills": profile.skills,
                "parsed_projects": [project.model_dump() for project in profile.projects],
                "parsed_education": profile.education,
                "parsed_target_roles": profile.target_roles,
                "skill_recall": _skill_recall(expected_skills, profile.skills),
                "role_overlap": _role_overlap(expected_role, profile.target_roles),
                "question_count": len(questions),
                "questions": [question.model_dump() for question in questions],
                "demo_evaluation": evaluation.model_dump(),
            }
        )

    summary = _summarize(results)
    report = {
        "csv_path": str(csv_path),
        "tested_rows": len(results),
        "summary": summary,
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path), "summary": summary}, ensure_ascii=False, indent=2))


def _read_rows(csv_path: Path, limit: int) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = []
        for row in reader:
            rows.append({key: value or "" for key, value in row.items()})
            if limit > 0 and len(rows) >= limit:
                break
        return rows


def _row_to_cv_text(row: dict[str, str]) -> str:
    if row.get("cv_text"):
        return row["cv_text"]
    if row.get("resume_text"):
        return row["resume_text"]
    if row.get("file_path"):
        path = Path(row["file_path"])
        if not path.is_absolute():
            path = ROOT / path
        return path.read_text(encoding="utf-8")

    candidate_id = row.get("candidate_id") or row.get("id") or "Unknown"
    skills = row.get("skills", "")
    qualification = row.get("qualification", "")
    experience_level = row.get("experience_level", "")
    job_role = row.get("job_role") or row.get("target_role") or ""

    return f"""
Candidate ID: {candidate_id}

Skills
{skills}

Experience
Experience level: {experience_level}
Target role: {job_role}

Education
{qualification}

Projects
Role Readiness Project
Candidate demonstrates skills related to {job_role}: {skills}.
"""


def _split_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _skill_recall(expected_skills: list[str], parsed_skills: list[str]) -> float:
    if not expected_skills:
        return 0.0
    parsed = {skill.lower() for skill in parsed_skills}
    matched = 0
    for skill in expected_skills:
        lowered = skill.lower()
        if lowered in parsed or any(lowered in item or item in lowered for item in parsed):
            matched += 1
    return round(matched / len(expected_skills), 3)


def _role_overlap(expected_role: str, parsed_roles: list[str]) -> float:
    expected_tokens = set(_tokens(expected_role))
    if not expected_tokens or not parsed_roles:
        return 0.0
    best = 0.0
    for role in parsed_roles:
        parsed_tokens = set(_tokens(role))
        if parsed_tokens:
            best = max(best, len(expected_tokens & parsed_tokens) / len(expected_tokens))
    return round(best, 3)


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in text.replace("/", " ").replace("-", " ").split()]


def _demo_answer(role: str, skills: list[str]) -> str:
    skill_text = ", ".join(skills[:4]) if skills else "relevant skills"
    return (
        f"For the {role} role, I would clarify requirements, use {skill_text}, "
        "break work into tasks, test the result, validate with users, and explain trade-offs."
    )


def _summarize(results: list[dict]) -> dict:
    if not results:
        return {
            "avg_skill_recall": 0,
            "avg_role_overlap": 0,
            "avg_question_count": 0,
            "avg_demo_score": 0,
        }

    return {
        "avg_skill_recall": round(
            sum(item["skill_recall"] for item in results) / len(results), 3
        ),
        "avg_role_overlap": round(
            sum(item["role_overlap"] for item in results) / len(results), 3
        ),
        "avg_question_count": round(
            sum(item["question_count"] for item in results) / len(results), 3
        ),
        "avg_demo_score": round(
            sum(item["demo_evaluation"]["overall_score"] for item in results)
            / len(results),
            3,
        ),
    }


if __name__ == "__main__":
    main()
