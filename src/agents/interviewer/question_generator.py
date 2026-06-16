from __future__ import annotations

import json

from cv_parser.extractor import LLMClient, parse_json_object
from rag.retriever import AnyVectorStore, retrieve_context
from schemas.cv_schema import CVProfile, Project
from schemas.question_schema import InterviewQuestion


def generate_questions(
    cv_profile: CVProfile,
    target_role: str | None = None,
    cv_context: list[str] | None = None,
    count: int = 5,
) -> list[InterviewQuestion]:
    role = target_role or (cv_profile.target_roles[0] if cv_profile.target_roles else "Intern")
    questions: list[InterviewQuestion] = []

    for project in cv_profile.projects[:2]:
        questions.append(_project_question(project, role))

    for skill in cv_profile.skills[:3]:
        questions.append(_skill_question(skill, role))

    questions.append(
        InterviewQuestion(
            question=(
                f"Neu duoc giao mot tinh nang moi cho vi tri {role}, ban se lam ro "
                "yeu cau va uu tien cong viec nhu the nao?"
            ),
            question_type="behavioral",
            difficulty="medium",
            expected_points=[
                "Clarify requirements",
                "Break down tasks",
                "Communicate trade-offs",
                "Validate with users or stakeholders",
            ],
        )
    )

    if cv_context:
        questions.append(
            InterviewQuestion(
                question="Hay tom tat noi dung CV context quan trong nhat va noi vi sao no lien quan den role.",
                question_type="cv_based",
                difficulty="easy",
                expected_points=["Mention relevant project", "Mention skills", "Connect to target role"],
            )
        )

    return questions[:count]


def generate_hybrid_questions(
    cv_profile: CVProfile,
    cv_id: str,
    target_role: str | None = None,
    count: int = 5,
    store: AnyVectorStore | None = None,
    llm_client: LLMClient | None = None,
) -> list[InterviewQuestion]:
    role = target_role or (cv_profile.target_roles[0] if cv_profile.target_roles else "Intern")
    evidence_queries = _build_evidence_queries(cv_profile, role, count)
    evidence_groups = [
        retrieve_context(query, top_k=2, cv_id=cv_id, store=store)
        for query in evidence_queries
    ]

    if llm_client is not None:
        questions = _generate_questions_with_llm(
            cv_profile=cv_profile,
            role=role,
            evidence_queries=evidence_queries,
            evidence_groups=evidence_groups,
            count=count,
            llm_client=llm_client,
        )
        if questions:
            return questions

    return _generate_questions_from_evidence(
        cv_profile=cv_profile,
        role=role,
        evidence_queries=evidence_queries,
        evidence_groups=evidence_groups,
        count=count,
    )


def _project_question(project: Project, role: str) -> InterviewQuestion:
    tech_points = project.tech_stack[:4] or ["Architecture", "Input/output", "Main challenges"]
    return InterviewQuestion(
        question=f"Ban hay giai thich project {project.name} va vai tro cua no voi vi tri {role}.",
        question_type="project_based",
        difficulty="medium",
        expected_points=[
            "Project goal",
            "Your responsibility",
            "Technical design",
            *tech_points,
        ],
    )


def _skill_question(skill: str, role: str) -> InterviewQuestion:
    return InterviewQuestion(
        question=f"Ban da su dung {skill} nhu the nao trong project hoac hoc tap?",
        question_type="technical",
        difficulty="easy",
        expected_points=[
            f"Explain {skill} usage",
            "Give a concrete example",
            "Mention limitation or trade-off",
            f"Connect to {role}",
        ],
    )


def _build_evidence_queries(cv_profile: CVProfile, role: str, count: int) -> list[str]:
    queries: list[str] = []
    for project in cv_profile.projects[:3]:
        queries.append(f"project {project.name} role technology result")
    for skill in cv_profile.skills[:3]:
        queries.append(f"{skill} project experience")
    queries.append(f"{role} requirements product technical behavioral")
    return queries[: max(count, 1)]


def _generate_questions_from_evidence(
    cv_profile: CVProfile,
    role: str,
    evidence_queries: list[str],
    evidence_groups: list[list[str]],
    count: int,
) -> list[InterviewQuestion]:
    base_questions = generate_questions(cv_profile, target_role=role, count=count)
    questions: list[InterviewQuestion] = []
    for index, question in enumerate(base_questions):
        evidence = evidence_groups[index] if index < len(evidence_groups) else []
        query = evidence_queries[index] if index < len(evidence_queries) else ""
        if evidence:
            question = question.model_copy(
                update={
                    "evidence": evidence,
                    "evidence_query": query,
                }
            )
        questions.append(question)
    return questions


def _generate_questions_with_llm(
    cv_profile: CVProfile,
    role: str,
    evidence_queries: list[str],
    evidence_groups: list[list[str]],
    count: int,
    llm_client: LLMClient,
) -> list[InterviewQuestion]:
    prompt = _build_hybrid_question_prompt(
        cv_profile=cv_profile,
        role=role,
        evidence_queries=evidence_queries,
        evidence_groups=evidence_groups,
        count=count,
    )
    try:
        response = llm_client(prompt)
        data = parse_json_object(response)
    except Exception:
        return []

    raw_questions = data.get("questions", [])
    if not isinstance(raw_questions, list):
        return []

    questions: list[InterviewQuestion] = []
    for index, item in enumerate(raw_questions[:count]):
        if not isinstance(item, dict):
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, list):
            evidence = evidence_groups[index] if index < len(evidence_groups) else []
        item["evidence"] = [str(value) for value in evidence]
        item.setdefault(
            "evidence_query",
            evidence_queries[index] if index < len(evidence_queries) else "",
        )
        try:
            questions.append(InterviewQuestion.model_validate(item))
        except Exception:
            continue
    return questions


def _build_hybrid_question_prompt(
    cv_profile: CVProfile,
    role: str,
    evidence_queries: list[str],
    evidence_groups: list[list[str]],
    count: int,
) -> str:
    evidence_payload = [
        {"query": query, "chunks": chunks}
        for query, chunks in zip(evidence_queries, evidence_groups)
    ]
    return f"""You are a technical interviewer for the role: {role}.

Generate {count} interview questions grounded only in the CV profile and CV evidence.

Rules:
- Do not invent technologies, companies, or projects not present in the evidence/profile.
- Include project_based, technical, and behavioral questions when possible.
- Every question must include evidence copied or summarized from the provided chunks.
- Return only valid JSON.

JSON schema:
{{
  "questions": [
    {{
      "question": "",
      "question_type": "project_based|technical|behavioral|cv_based",
      "difficulty": "easy|medium|hard",
      "expected_points": [],
      "evidence": [],
      "evidence_query": ""
    }}
  ]
}}

CV profile:
{json.dumps(cv_profile.model_dump(), ensure_ascii=False)}

CV evidence:
{json.dumps(evidence_payload, ensure_ascii=False)}
"""
