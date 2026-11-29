# Project Rules: RAAPID Grounded Clinical GenAI Micro-Service
- Language: Python 3.11+, FastAPI, Pydantic v2, pytest.
- Code style: Clean, modular, readable Python. No lambda functions, no cluttered inline comments.
- LLM Provider: Use Google Gemini API (e.g., gemini-2.5-flash) via `google-genai` SDK (or OpenAI-compatible interface via env var) with native function calling and structured JSON output.
- Embeddings: Local/in-memory (e.g., `sentence-transformers` or TF-IDF/BM25 hybrid) so it runs offline with zero hosted DB dependencies.
- Strict Grounding: Never allow parametric answers. Every factual claim must map to a retrieved `chunk_id`.
- Testing: After every phase, write and run `pytest` tests before moving on.