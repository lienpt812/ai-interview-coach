from __future__ import annotations

from pydantic import BaseModel, Field


class InterviewQuestion(BaseModel):
    question: str
    question_type: str = "technical"
    difficulty: str = "medium"
    expected_points: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    evidence_query: str = ""


class FollowUpQuestion(BaseModel):
    follow_up_question: str
    reason: str = ""
    difficulty: str = "medium"
