from __future__ import annotations

from pydantic import BaseModel, Field


class Project(BaseModel):
    name: str = ""
    description: str = ""
    tech_stack: list[str] = Field(default_factory=list)


class CVProfile(BaseModel):
    skills: list[str] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    education: str = ""
    certificates: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
