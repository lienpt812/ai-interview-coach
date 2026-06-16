# AI Interview Coach

AI Interview Coach is a mock interview system for IT students, interns, and junior candidates. It parses a CV, builds a structured candidate profile, retrieves CV evidence with a lightweight RAG pipeline, generates interview questions, evaluates answers, creates follow-up questions, and produces a final coaching report.

The project is designed to work **offline by default** and use **LLMs optionally** for higher-quality AI behavior.

## Main Flow

```text
CV upload
-> PDF/DOCX/TXT reader
-> text cleaning
-> CV profile extraction
-> user review
-> CV chunking + embedding
-> vector store retrieval
-> question generation
-> answer evaluation
-> follow-up question
-> final coaching report
```

## Offline vs LLM

| Part | Offline | Optional LLM |
|---|---|---|
| Read PDF/DOCX/TXT | PyMuPDF, python-docx, text reader | No |
| Extract CV profile | Rule-based extraction | Better semantic extraction |
| RAG retrieval | Chunking, `HashingEmbedder`, JSON vector store | No |
| Question generation | Template/rule-based fallback | Grounded CV-based questions |
| Answer evaluation | Heuristic rubric fallback | LLM-based JSON scoring |
| Follow-up questions | Rule-based logic | No |
| Final report | Rule-based coaching report | No |

LLM mode currently supports Gemini and OpenAI. It is used for:

- CV extraction from messy or complex CVs.
- Interview question generation grounded in CV evidence.
- Answer evaluation using strict JSON output.

## Answer Evaluation

The evaluator scores each answer with this rubric:

| Dimension | Weight |
|---|---:|
| Accuracy | 40% |
| Completeness | 25% |
| Clarity | 20% |
| Problem Solving | 15% |

LLM evaluation input:

```text
Question + Candidate Answer + Expected Points + Target Role + CV Evidence
```

Expected output:

```json
{
  "accuracy": 85,
  "completeness": 75,
  "clarity": 80,
  "problem_solving": 70,
  "overall_score": 78,
  "feedback": "...",
  "missing_points": [],
  "better_answer": "...",
  "confidence": "high"
}
```

If LLM evaluation fails or is disabled, the system automatically falls back to the offline heuristic evaluator.

## Follow-Up Logic

Conversation mode generates the next question after each answer:

- Short answer -> ask for a more concrete example.
- Missing expected point -> ask about the missing point.
- Strong answer -> increase difficulty with a scaling or changing-requirement question.

## Final Report

After the interview, the system creates a coaching report with:

- Final score
- Candidate level
- Strengths
- Weaknesses
- Learning roadmap
- Project improvement suggestions

Level mapping:

| Score | Level |
|---:|---|
| 85-100 | Strong Fresher / Junior-ready |
| 70-84 | Fresher-ready |
| 50-69 | Intern-ready |
| 0-49 | Beginner |

## Run

Install dependencies:

```powershell
cd d:\abc\ai-interview-coach
python -m pip install -r requirements.txt
```

Start the web app:

```powershell
uvicorn api:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

## LLM Setup

Offline mode does not require an API key.

For LLM mode, create `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
```

Do not commit `.env`.

## API

```text
GET  /api/health
POST /api/sessions
GET  /api/sessions/{session_id}
POST /api/sessions/{session_id}/approve
POST /api/sessions/{session_id}/answers
POST /api/sessions/{session_id}/complete
```

Submit answer with optional LLM scoring:

```json
{
  "question_index": 0,
  "answer": "I built the FastAPI backend, designed the database schema, tested endpoints, and documented trade-offs.",
  "generate_next": true,
  "use_llm": true,
  "provider": "gemini"
}
```

## CLI Examples

```powershell
python src\app.py data\cvs\sample_cv_01.txt --pretty
python src\app.py data\cvs\sample_cv_01.txt --pretty --use-llm --provider gemini
python src\app.py data\cvs\sample_cv_01.txt --questions --target-role "Backend Intern" --question-count 5
python src\app.py data\cvs\sample_cv_01.txt --demo --target-role "Backend Intern"
```

## Check

```powershell
python -m compileall src experiments
```

## Tech Stack

- Python
- FastAPI
- Pydantic
- PyMuPDF
- python-docx
- Optional Gemini/OpenAI
- Optional sentence-transformers
- Optional ChromaDB

## Limitations

- Default CV extraction is rule-based, so complex CVs may need LLM mode.
- Default retrieval uses `HashingEmbedder` and JSON vector store for offline demos.
- LLM scoring should be calibrated before production use.
- Follow-up generation is still rule-based.
