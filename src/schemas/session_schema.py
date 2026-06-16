
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from schemas.cv_schema import CVProfile
from schemas.evaluation_schema import InterviewTurn
from schemas.question_schema import InterviewQuestion
from schemas.report_schema import FinalReport


SessionStatus = Literal["pending_review", "ready", "in_progress", "completed"]
InterviewMode = Literal["fixed", "conversation"]


class CVReview(BaseModel):
    needs_user_review: bool = True
    review_notes: list[str] = Field(default_factory=list)
    profile: CVProfile


class InterviewSession(BaseModel):
    session_id: str
    cv_id: str
    target_role: str = "Intern"
    interview_mode: InterviewMode = "fixed"
    status: SessionStatus = "pending_review"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cv_profile: CVProfile
    cv_review: CVReview
    questions: list[InterviewQuestion] = Field(default_factory=list)
    interview_history: list[InterviewTurn] = Field(default_factory=list)
    final_report: FinalReport | None = None

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()
