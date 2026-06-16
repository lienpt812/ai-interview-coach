from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from typing import Any

from cv_parser.cleaner import split_sections
from schemas.cv_schema import CVProfile, Project


LLMClient = Callable[[str], str]

KNOWN_SKILLS = [
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "SQL",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "FastAPI",
    "Flask",
    "Django",
    "React",
    "Next.js",
    "Node.js",
    "Docker",
    "Kubernetes",
    "Git",
    "CI/CD",
    "Machine Learning",
    "Deep Learning",
    "TensorFlow",
    "PyTorch",
    "Scikit-learn",
    "LangChain",
    "LangGraph",
    "ChromaDB",
    "RAG",
    "LLM",
    "Gemini API",
    "OpenAI API",
    "REST API",
    "Product Management",
    "Business Analysis",
    "Data Analytics",
    "Requirement Gathering",
    "System Analysis",
    "Use Case Diagram",
    "Activity Diagram",
    "Sequence Diagram",
    "ERD",
]

PROJECT_STOP_PREFIXES = (
    "role:",
    "deliverables:",
    "portfolio:",
    "github:",
    "demo:",
    "link:",
)

PROJECT_SKIP_LINES = {
    "in progress",
    "projects",
    "project",
    "academic projects",
    "personal projects",
}

PROJECT_TITLE_ENDINGS = (
    "platform",
    "system",
    "analysis",
    "prediction",
    "application",
    "app",
    "website",
    "chatbot",
    "dashboard",
    "model",
    "api",
)


def build_cv_extraction_prompt(cv_text: str) -> str:
    limited_cv_text = _limit_llm_cv_text(cv_text)
    return f"""You are an AI assistant specialized in analyzing IT candidate CVs.

Extract information from the CV below into valid JSON.

Rules:
- Do not invent information.
- Use empty arrays or empty strings when data is missing.
- Return only valid JSON.

JSON schema:
{{
  "skills": [],
  "projects": [
    {{"name": "", "description": "", "tech_stack": []}}
  ],
  "experience": [],
  "education": "",
  "certificates": [],
  "target_roles": [],
  "strengths": [],
  "weaknesses": []
}}

CV:
{limited_cv_text}
"""


def extract_cv_profile(cv_text: str, llm_client: LLMClient | None = None) -> CVProfile:
    if llm_client is None:
        return extract_cv_profile_rule_based(cv_text)

    prompt = build_cv_extraction_prompt(cv_text)
    raw_response = llm_client(prompt)
    data = parse_json_object(raw_response)
    return CVProfile.model_validate(data)


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object.")
    return parsed


def extract_cv_profile_rule_based(cv_text: str) -> CVProfile:
    sections = split_sections(cv_text)
    skills = _extract_skills(cv_text)
    projects = _extract_projects(sections, cv_text, skills)
    experience = _extract_bullets_from_sections(sections, ["experience", "work experience"])
    education = _extract_education(sections, cv_text)
    certificates = _extract_bullets_from_sections(sections, ["certificates", "certifications"])
    target_roles = _infer_target_roles(skills, projects, cv_text)
    strengths = _infer_strengths(skills, projects, experience)
    weaknesses = _infer_weaknesses(skills)

    return CVProfile(
        skills=skills,
        projects=projects,
        experience=experience,
        education=education,
        certificates=certificates,
        target_roles=target_roles,
        strengths=strengths,
        weaknesses=weaknesses,
    )


def _extract_skills(text: str) -> list[str]:
    found: list[str] = []
    lowered = text.lower()

    for skill in KNOWN_SKILLS:
        pattern = re.escape(skill.lower()).replace("\\ ", r"[\s\-]+")
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", lowered):
            found.append(skill)

    return _unique(found)


def _extract_projects(
    sections: dict[str, str], text: str, skills: list[str]
) -> list[Project]:
    project_text = sections.get("projects") or sections.get("project") or ""
    if not project_text:
        return []

    heading_projects = _extract_projects_from_headings(project_text, skills)
    if heading_projects:
        return heading_projects

    project_blocks = _split_blocks(project_text)
    projects: list[Project] = []
    for block in project_blocks:
        lines = [line.strip(" -\t") for line in block.splitlines() if line.strip()]
        if not lines:
            continue

        name = _clean_project_name(lines[0])
        description = " ".join(lines[1:]).strip() or lines[0].strip()
        tech_stack = [skill for skill in skills if skill.lower() in block.lower()]
        projects.append(
            Project(
                name=name or "Unnamed Project",
                description=description,
                tech_stack=tech_stack,
            )
        )

    if projects:
        return projects

    # Last-resort extraction for compact CVs with no bullet formatting.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        if "project" in sentence.lower():
            projects.append(
                Project(
                    name="Project",
                    description=sentence.strip(),
                    tech_stack=[skill for skill in skills if skill.lower() in sentence.lower()],
                )
            )
    return projects


def _extract_projects_from_headings(project_text: str, skills: list[str]) -> list[Project]:
    lines = [line.strip(" -\t") for line in project_text.splitlines() if line.strip()]
    projects: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for line in lines:
        normalized = line.lower().strip(" :-")
        if _is_noise_project_line(line):
            continue

        if _looks_like_project_title(line):
            current = {"name": _clean_project_name(line), "description_lines": []}
            projects.append(current)
            continue

        if current is not None:
            current["description_lines"].append(line)

    parsed: list[Project] = []
    for project in projects:
        name = str(project["name"]).strip()
        if not name or name.lower() in PROJECT_SKIP_LINES:
            continue

        description = " ".join(project["description_lines"]).strip()
        source = f"{name} {description}"
        parsed.append(
            Project(
                name=name,
                description=description,
                tech_stack=[skill for skill in skills if skill.lower() in source.lower()],
            )
        )

    return parsed


def _extract_bullets_from_sections(sections: dict[str, str], names: list[str]) -> list[str]:
    for name in names:
        content = sections.get(name)
        if content:
            return [_normalize_bullet(line) for line in content.splitlines() if line.strip()]
    return []


def _extract_education(sections: dict[str, str], text: str) -> str:
    education = sections.get("education", "").strip()
    if education:
        lines = [line.strip(" -\t") for line in education.splitlines() if line.strip()]
        return " ".join(lines)

    patterns = [
        r"(computer science[^\n,.]*)",
        r"(software engineering[^\n,.]*)",
        r"(information technology[^\n,.]*)",
        r"(bachelor[^\n,.]*)",
        r"(university[^\n,.]*)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _infer_target_roles(skills: list[str], projects: list[Project], text: str) -> list[str]:
    skill_set = {skill.lower() for skill in skills}
    roles: list[str] = []

    explicit_roles = re.findall(
        r"\b((?:Product Owner|Business Analyst|Data Analyst|AI Engineer|Backend Developer|Frontend Developer|Software Engineer)\s+Intern)\b",
        text,
        flags=re.IGNORECASE,
    )
    roles.extend(_title_role(role) for role in explicit_roles)

    if {"product management", "business analysis", "requirement gathering", "system analysis"} & skill_set:
        roles.append("Product Owner Intern")
        roles.append("Business Analyst Intern")
    if {"machine learning", "deep learning", "pytorch", "tensorflow", "llm", "rag"} & skill_set:
        roles.append("AI Intern")
    if {"fastapi", "django", "flask", "node.js", "sql", "postgresql", "mysql"} & skill_set:
        roles.append("Backend Intern")
    if {"react", "next.js", "javascript", "typescript"} & skill_set:
        roles.append("Frontend Intern")
    if not roles and projects:
        roles.append("Software Engineer Intern")

    return _unique(roles)


def _infer_strengths(
    skills: list[str], projects: list[Project], experience: list[str]
) -> list[str]:
    strengths: list[str] = []
    if skills:
        strengths.append("Has identifiable technical skills")
    if projects:
        strengths.append("Has project experience to discuss in interviews")
    if experience:
        strengths.append("Has work or practical experience")
    return strengths


def _infer_weaknesses(skills: list[str]) -> list[str]:
    skill_set = {skill.lower() for skill in skills}
    weaknesses: list[str] = []
    if "docker" not in skill_set:
        weaknesses.append("Deployment experience is not clearly shown")
    if not {"sql", "postgresql", "mysql", "mongodb"} & skill_set:
        weaknesses.append("Database skills are not clearly shown")
    if not skills:
        weaknesses.append("Technical skills are not clearly listed")
    return weaknesses


def _split_blocks(text: str) -> list[str]:
    blocks = re.split(r"\n\s*\n|(?=\n\s*[-*]\s+[A-Z0-9])", text)
    return [block.strip() for block in blocks if block.strip()]


def _clean_project_name(line: str) -> str:
    line = _normalize_bullet(line)
    line = re.sub(r"^(in progress|completed|ongoing)\s+", "", line, flags=re.IGNORECASE)
    line = re.sub(r"^(project\s*[:\-]\s*)", "", line, flags=re.IGNORECASE)
    return line.strip(" :-")


def _normalize_bullet(line: str) -> str:
    return re.sub(r"^\s*[-*•]\s*", "", line).strip()


def _looks_like_project_title(line: str) -> bool:
    cleaned = _clean_project_name(line)
    lowered = cleaned.lower()
    words = re.findall(r"[A-Za-z0-9+#.]+", cleaned)

    if lowered in PROJECT_SKIP_LINES:
        return False
    if len(words) < 2 or len(words) > 10:
        return False
    if "," in cleaned:
        return False
    if "." in cleaned and "..." not in cleaned:
        return False
    if any(lowered.startswith(prefix) for prefix in PROJECT_STOP_PREFIXES):
        return False
    if re.search(r"\b(gpa|seeking|experienced|interests?|student at|graduation)\b", lowered):
        return False
    if lowered.startswith(
        (
            "analyzed ",
            "designed ",
            "developed ",
            "modeled ",
            "performed ",
            "conducted ",
            "generated ",
            "built ",
            "created ",
            "implemented ",
        )
    ):
        return False
    if any(lowered.endswith(ending) for ending in PROJECT_TITLE_ENDINGS):
        return True
    return bool(re.search(r"[A-Z][a-z]+(?:[A-Z][a-z]+)?\s+[A-Z]", cleaned))


def _is_noise_project_line(line: str) -> bool:
    cleaned = _clean_project_name(line)
    lowered = cleaned.lower().strip(" :-")
    if lowered in PROJECT_SKIP_LINES:
        return True
    if len(cleaned) > 140:
        return True
    return bool(
        re.search(
            r"\b(final-year|gpa|seeking|interests?|experienced in|expected graduation)\b",
            lowered,
        )
    )


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            output.append(value)
    return output


def _title_role(role: str) -> str:
    known = {
        "ai": "AI",
    }
    words = []
    for word in role.split():
        words.append(known.get(word.lower(), word.capitalize()))
    return " ".join(words)


def _limit_llm_cv_text(cv_text: str) -> str:
    raw_limit = os.getenv("AI_COACH_MAX_LLM_CV_CHARS", "12000").strip()
    try:
        limit = int(raw_limit)
    except ValueError:
        limit = 12000

    if limit <= 0 or len(cv_text) <= limit:
        return cv_text

    return (
        cv_text[:limit]
        + "\n\n[TRUNCATED: CV text was shortened before sending to the LLM.]"
    )
