from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class EvaluationResult(BaseModel):
    overall_score: int = 0
    accuracy: int = 0
    completeness: int = 0
    clarity: int = 0
    problem_solving: int = 0
    feedback: str = ""
    missing_points: list[str] = Field(default_factory=list)
    better_answer: str = ""
    evidence_used: list[str] = Field(default_factory=list)
    confidence: str = "medium"

    @field_validator(
        "overall_score",
        "accuracy",
        "completeness",
        "clarity",
        "problem_solving",
    )
    @classmethod
    def clamp_score(cls, value: int) -> int:
        return max(0, min(100, value))


class InterviewTurn(BaseModel):
    question: str
    answer: str
    score: int = 0
    feedback: str = ""
    question_type: str = "technical"
    difficulty: str = "medium"
    evidence: list[str] = Field(default_factory=list)
