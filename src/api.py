from __future__ import annotations

import shutil
from time import perf_counter
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from llm_client import LLMClientError, build_llm_client
from session_manager import (
    answer_session_question,
    approve_cv_review,
    complete_session,
    create_interview_session,
    load_session,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="AI Interview Coach API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class ApproveReviewRequest(BaseModel):
    file_path: str
    question_count: int = 5
    interview_mode: str = "fixed"
    use_llm: bool = False
    provider: str = "gemini"
    model: str | None = None


class AnswerRequest(BaseModel):
    question_index: int
    answer: str
    generate_next: bool = True
    use_llm: bool = False
    provider: str = "gemini"
    model: str | None = None


@app.get("/")
def index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/sessions")
async def create_session(
    cv_file: UploadFile = File(...),
    target_role: str = Form("Intern"),
    use_llm: bool = Form(False),
    provider: str = Form("gemini"),
    model: str | None = Form(None),
) -> dict:
    started = perf_counter()
    file_path = _save_upload(cv_file)
    llm_client = _optional_llm_client(use_llm, provider, model)
    try:
        session = create_interview_session(
            file_path,
            target_role=target_role,
            llm_client=llm_client,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = session.model_dump()
    payload["file_path"] = str(file_path)
    payload["processing_ms"] = round((perf_counter() - started) * 1000)
    payload["mode"] = provider if use_llm else "offline"
    return payload


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    try:
        return load_session(session_id).model_dump()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found.") from exc


@app.post("/api/sessions/{session_id}/approve")
def approve_review(session_id: str, request: ApproveReviewRequest) -> dict:
    started = perf_counter()
    llm_client = _optional_llm_client(request.use_llm, request.provider, request.model)
    try:
        session = approve_cv_review(
            session_id=session_id,
            file_path=request.file_path,
            count=request.question_count,
            interview_mode=request.interview_mode,
            llm_client=llm_client,
        )
        payload = session.model_dump()
        payload["processing_ms"] = round((perf_counter() - started) * 1000)
        payload["mode"] = request.provider if request.use_llm else "offline"
        return payload
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session or CV file not found.") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/answers")
def submit_answer(session_id: str, request: AnswerRequest) -> dict:
    llm_client = _optional_llm_client(request.use_llm, request.provider, request.model)
    try:
        session = answer_session_question(
            session_id=session_id,
            question_index=request.question_index,
            answer=request.answer,
            generate_next=request.generate_next,
            llm_client=llm_client,
        )
        latest_turn = session.interview_history[-1] if session.interview_history else None
        return {
            "session": session.model_dump(),
            "latest_turn": latest_turn.model_dump() if latest_turn else None,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found.") from exc
    except IndexError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/complete")
def finish_session(session_id: str) -> dict:
    try:
        return complete_session(session_id).model_dump()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Session not found.") from exc


def _save_upload(cv_file: UploadFile) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = Path(cv_file.filename or "cv.txt").name
    destination = UPLOAD_DIR / filename
    with destination.open("wb") as output:
        shutil.copyfileobj(cv_file.file, output)
    return destination


def _optional_llm_client(
    use_llm: bool,
    provider: str,
    model: str | None,
):
    if not use_llm:
        return None
    try:
        return build_llm_client(provider=provider, model=model)
    except LLMClientError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
