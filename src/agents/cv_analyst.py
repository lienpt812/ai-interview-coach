from __future__ import annotations

from typing import Any

from schemas.cv_schema import CVProfile


def analyze_cv(cv_profile: CVProfile) -> dict[str, Any]:
    return {
        "profile_summary": _summary(cv_profile),
        "main_skills": cv_profile.skills[:8],
        "risk_points": cv_profile.weaknesses,
        "suggested_roles": cv_profile.target_roles,
    }


def _summary(cv_profile: CVProfile) -> str:
    project_count = len(cv_profile.projects)
    skill_count = len(cv_profile.skills)
    role = cv_profile.target_roles[0] if cv_profile.target_roles else "Intern"
    return (
        f"Ung vien co {skill_count} ky nang duoc nhan dien, "
        f"{project_count} project va phu hop nhat voi role {role}."
    )
