# RAAPID Grounded Clinical GenAI Micro-Service

This project implements a grounded synthetic-clinical RAG and tool-calling service with FastAPI, Pydantic v2, Gemini function calling, a deterministic offline provider, strict citation validation, and prompt/release evaluation.

## Quickstart

From Windows PowerShell:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gemini]"
copy .env.example .env
python -m pytest
uvicorn src.api:create_app --factory --host 127.0.0.1 --port 8000
```

Environment variables:

```text
LLM_PROVIDER=mock
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.1-flash-lite
TOOL_TIMEOUT_SECONDS=2.0
SIMULATE_TOOL_TIMEOUT=false
```

## Demo and evaluation

Offline:

```powershell
python scripts/demo.py
python evals/run_eval.py
```

Live Gemini:

```powershell
$env:LLM_PROVIDER="gemini"
$env:GEMINI_API_KEY="<your-key>"
python scripts/demo.py --live
python evals/run_eval.py --live
```

Live mode requires the optional Gemini dependency installed with `.[gemini]`.

## API

```text
POST /query
GET /health
GET /ready
```

Example:

```json
{
  "query": "What CKD stage is documented?",
  "patient_id": "optional-synthetic-id",
  "prompt_version": "v2"
}
```

## Repository layout

- `src/corpus.py` - synthetic corpus loading and chunking
- `src/retrieval.py` - BM25, optional local embeddings, hybrid ranking, fail-close threshold
- `src/tools.py` - typed mock tools and timeout executor
- `src/agent.py` - Gemini/mock provider, tool loop, repair, and provenance validation
- `src/schemas.py` - Pydantic v2 response models
- `src/api.py` - FastAPI endpoints and redacted structured logging
- `prompts/` - v1/v2 prompts and change log
- `evals/` - offline/live eval runner and results
- `scripts/demo.py` - three-case walkthrough
- `tests/` - pytest verification suites
- [Architecture note](docs/task1_architecture_note.md)
- [Task 2 answers](docs/task2_written_answers.md)

## Evaluation artifacts

- [evals/results.json](evals/results.json)
- [evals/comparison.md](evals/comparison.md)

Current offline metrics: schema validity `1.0`, citation recall `0.7917`, hallucination count `0`, guardrail pass `1.0`, and malformed-output rate `0.0`.

## Safety

The corpus is synthetic and contains no real PHI. This implementation is not approved for real charting or payer submission. Real deployment requires HITL clinical/coding review, approved PHI handling, HIPAA controls, a BAA, encryption, RBAC, auditing, and validation before use.
