from __future__ import annotations

from pathlib import Path

from cv_parser.cleaner import clean_cv_text
from cv_parser.extractor import LLMClient, extract_cv_profile
from cv_parser.pdf_reader import extract_text
from schemas.cv_schema import CVProfile


def parse_cv_file(file_path: str | Path, llm_client: LLMClient | None = None) -> CVProfile:
    raw_text = extract_text(file_path)
    return parse_cv_text(raw_text, llm_client=llm_client)


def parse_cv_text(raw_text: str, llm_client: LLMClient | None = None) -> CVProfile:
    cleaned_text = clean_cv_text(raw_text)
    return extract_cv_profile(cleaned_text, llm_client=llm_client)
