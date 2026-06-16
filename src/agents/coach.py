from __future__ import annotations

from schemas.cv_schema import CVProfile
from schemas.evaluation_schema import InterviewTurn
from schemas.report_schema import FinalReport, RoadmapItem


def generate_final_report(
    cv_profile: CVProfile,
    interview_history: list[InterviewTurn],
) -> FinalReport:
    scores = [turn.score for turn in interview_history]
    final_score = round(sum(scores) / len(scores)) if scores else 0
    level = _classify_level(final_score)

    strengths = list(cv_profile.strengths)
    if any(turn.score >= 80 for turn in interview_history):
        strengths.append("Co cau tra loi tot o mot so cau hoi phong van")
    if cv_profile.projects:
        strengths.append("Co project de khai thac trong phong van")

    weaknesses = list(cv_profile.weaknesses)
    low_turns = [turn for turn in interview_history if turn.score < 70]
    if low_turns:
        weaknesses.append("Can tra loi co cau truc va day du hon")

    roadmap = _build_roadmap(cv_profile, weaknesses)
    suggestions = _project_suggestions(cv_profile)

    return FinalReport(
        final_score=final_score,
        level=level,
        strengths=_unique(strengths),
        weaknesses=_unique(weaknesses),
        learning_roadmap=roadmap,
        project_improvement_suggestions=suggestions,
    )


def _classify_level(score: int) -> str:
    if score >= 85:
        return "Strong Fresher / Junior-ready"
    if score >= 70:
        return "Fresher-ready"
    if score >= 50:
        return "Intern-ready"
    return "Beginner"


def _build_roadmap(cv_profile: CVProfile, weaknesses: list[str]) -> list[RoadmapItem]:
    topics = ["Interview answer structure", "Project deep dive", "System design basics", "Mock interview review"]
    skill_set = {skill.lower() for skill in cv_profile.skills}
    if "docker" not in skill_set:
        topics[2] = "Docker and deployment basics"
    if not {"sql", "postgresql", "mysql", "mongodb"} & skill_set:
        topics[1] = "Database and data modeling basics"

    return [
        RoadmapItem(week=index + 1, topic=topic, task=_task_for_topic(topic, weaknesses))
        for index, topic in enumerate(topics)
    ]


def _task_for_topic(topic: str, weaknesses: list[str]) -> str:
    if "Docker" in topic:
        return "Deploy mot app FastAPI don gian bang Docker va viet lai cac buoc."
    if "Database" in topic:
        return "Thiet ke ERD va viet 10 cau SQL cho project cua ban."
    if "Project" in topic:
        return "Viet 1 trang project brief gom goal, architecture, trade-off va metrics."
    if "Mock" in topic:
        return "Tra loi lai cac cau diem thap, ghi am va cham diem theo rubric."
    return "Luyen cau tra loi theo STAR: Situation, Task, Action, Result."


def _project_suggestions(cv_profile: CVProfile) -> list[str]:
    if not cv_profile.projects:
        return ["Bo sung it nhat 1 project co mo ta goal, tech stack, role va ket qua."]
    return [
        "Them metrics cho project: latency, accuracy, user count, conversion hoac business impact.",
        "Lam ro vai tro ca nhan trong tung project.",
        "Bo sung trade-off ky thuat va ly do chon cong nghe.",
    ]


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            output.append(value)
    return output
