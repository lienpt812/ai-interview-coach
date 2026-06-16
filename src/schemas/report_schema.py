from __future__ import annotations

from pydantic import BaseModel, Field


class RoadmapItem(BaseModel):
    week: int
    topic: str
    task: str


class FinalReport(BaseModel):
    final_score: int = 0
    level: str = "Beginner"
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    learning_roadmap: list[RoadmapItem] = Field(default_factory=list)
    project_improvement_suggestions: list[str] = Field(default_factory=list)
