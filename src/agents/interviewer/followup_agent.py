from __future__ import annotations

from schemas.question_schema import FollowUpQuestion, InterviewQuestion


def generate_followup(question: InterviewQuestion, answer: str) -> FollowUpQuestion:
    normalized = answer.strip()
    if len(normalized.split()) < 25:
        return FollowUpQuestion(
            follow_up_question="Ban co the dua ra mot vi du cu the hon va giai thich cac buoc ban da lam khong?",
            reason="Cau tra loi con ngan va thieu vi du cu the.",
            difficulty=question.difficulty,
        )

    missing_points = [
        point
        for point in question.expected_points
        if point.lower() not in normalized.lower()
    ]
    if missing_points:
        return FollowUpQuestion(
            follow_up_question=f"Ban hay noi ro hon ve diem nay: {missing_points[0]}.",
            reason="Cau tra loi chua cham vao mot expected point quan trong.",
            difficulty=question.difficulty,
        )

    return FollowUpQuestion(
        follow_up_question="Neu scale gap 10 lan hoac yeu cau thay doi, ban se dieu chinh cach lam nhu the nao?",
        reason="Cau tra loi da on, co the tang do kho de kiem tra kha nang mo rong.",
        difficulty="hard",
    )
