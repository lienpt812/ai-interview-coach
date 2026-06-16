from __future__ import annotations

import re


SECTION_HEADERS = {
    "skills",
    "technical skills",
    "projects",
    "project",
    "experience",
    "work experience",
    "education",
    "certificates",
    "certifications",
}


def clean_cv_text(raw_text: str) -> str:
    """Normalize extracted CV text without destroying section boundaries."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {"summary": []}
    current = "summary"

    for line in text.splitlines():
        normalized = re.sub(r"[:\-]+$", "", line.strip().lower())
        if normalized in SECTION_HEADERS:
            current = normalized
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)

    return {name: "\n".join(lines).strip() for name, lines in sections.items()}
