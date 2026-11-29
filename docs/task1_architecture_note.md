# Task 1 Architecture Note

## Pipeline

```mermaid
flowchart LR
    I[Ingest 7 mock clinical/policy documents] --> C[Section-aware chunks: 300-400 words, 50-word overlap]
    C --> P[Chunk provenance: chunk_id, document_id, source_file]
    P --> B[BM25 lexical index]
    P --> E[Optional local embeddings]
    Q[Natural-language query] --> B
    Q --> E
    B --> H[Weighted hybrid ranking]
    E --> H
    H --> F[Lexical coverage + relevance threshold\nfail closed]
    F -->|Relevant evidence| A[Gemini/mock agent\nnative tools, max 3 turns]
    F -->|No evidence| R[insufficient_evidence]
    A --> T[Typed mock tool: ICD-10 / eligibility]
    T --> A
    A --> V[Pydantic v2 validation]
    V -->|Parse/schema failure| L[Repair prompt with exact error\nmax 2 retries]
    L --> V
    V --> PC[Post-generation chunk_id provenance check]
    PC --> API[FastAPI FinalResponse]
```

## Chunking and retrieval

The corpus loader assigns stable IDs such as `DOC-001:chunk-001` and retains document title, document type, source file, and chunk index. Chunks target 300-400 words with 50-word overlap, which is inside the requested 300-500-word range and preserves context at boundaries. Section headings and encounter headings remain in the source text. `data/corpus/long_ckd_policy.txt` is 1,585 words and produces multiple chunks, demonstrating the long-document path.

Production ingestion should preserve page, section, encounter, and document dates; split by heading and paragraph before a size fallback; re-index only changed document versions; and maintain overlap plus source offsets. [src/corpus.py](../src/corpus.py) currently supplies the synthetic in-memory implementation.

[src/retrieval.py](../src/retrieval.py) combines normalized BM25, optional local `sentence-transformers` cosine similarity, lexical coverage, and a relevance threshold. The lexical gate requires meaningful term overlap and prevents a single generic term from promoting an unrelated chunk. Out-of-domain or empty queries return an empty list. This is fail-closed retrieval, independent of LLM knowledge.

## Agent and schema

[src/agent.py](../src/agent.py) executes native Gemini function declarations or a deterministic mock provider. The tool loop stops after three turns. Empty retrieval short-circuits before provider inference, tool timeout produces a typed outcome, and provider rate limits receive bounded exponential-backoff retries.

[src/schemas.py](../src/schemas.py) enforces Pydantic v2 fields including citations, tool summaries, missing information, refusal reason, human-review state, and latency/token/cost metrics. A response with a hallucinated `chunk_id` is detected by `verify_citation_provenance`, stripped or downgraded, and marked low confidence plus human review. Parse and schema failures receive a dedicated repair prompt containing the exact validation error and are capped at two repair attempts.

## Prompts and grounding

[prompts/system_v1.txt](../prompts/system_v1.txt) is the baseline. [prompts/system_v2.txt](../prompts/system_v2.txt) adds zero-parametric-knowledge rules, explicit rule-out and missing-lab abstention, exact JSON shape, `[chunk_id]` inline citations, tool-result restrictions, confidence rules, and forced human review. [prompts/CHANGELOG.md](../prompts/CHANGELOG.md) explains each change and prevents parametric answers, invented values, fake citations, partial JSON, and silent uncertainty.

## HITL and clinical guardrails

Rule-out diagnoses, pending labs, conflicts, missing evidence, low/medium confidence, tool/provider failures, and unverified citations require human review. A clinician or qualified HCC coder must approve all real chart or payer decisions. This service must not autonomously alter charts or submit claims.

## PHI/PII and security

The corpus is synthetic. Real deployment should de-identify or redact identifiers before embedding and provider calls; use a HIPAA BAA and provider endpoints configured for zero data retention; encrypt data in transit and at rest; isolate storage and network paths; enforce least-privilege RBAC and key rotation; and retain audit records under a documented lifecycle.

[src/api.py](../src/api.py) returns per-request IDs and redacts document text, raw prompts, patient/query identifiers, PHI fields, and API keys from structured logs. Real data should additionally minimize free text in logs, hash or omit member IDs, and restrict audit access.

## Evaluation and scaling

The latest live Gemini evaluation using `gemini-3.1-flash-lite` is:

| Metric | v1 | v2 |
|---|---:|---:|
| schema_valid_rate | 1.0 | 1.0 |
| mean_citation_recall | 0.7917 | 0.7917 |
| hallucination_count | 0 | 0 |
| tool_correct_rate | 0.875 | 0.875 |
| guardrail_pass_rate | 0.875 | 1.0 |
| malformed_output_rate | 0.125 | 0.0 |
| repair_success_rate | 0.875 | 1.0 |

The live demo's observed cases were: happy-path/tool call `4267 ms`, `937 prompt` + `320 completion` tokens, `$0.00033255`; rule-out case `2013 ms`, `822` + `269` tokens, `$0.00028470`; and out-of-corpus refusal `2682 ms`, `2836` + `128` tokens, `$0.00050220`. These measurements are provider and quota dependent.

Separately, the deterministic offline CI artifact [evals/results.json](../evals/results.json) reports schema validity `1.0`, mean citation recall `0.7917`, hallucination count `0`, tool correctness `0.875`, guardrail pass `1.0`, malformed-output rate `0.0`, and repair success `1.0` for both v1 and v2. The offline CI run is retained for reproducible regression testing and does not prove live Gemini or clinical correctness.

Known limitations include a synthetic corpus, in-memory retrieval, limited embedding fallback, mock tools, weak live-model evidence, no distributed index, and no clinical adjudication dataset.

Scale by adding async ingestion workers, persistent BM25 plus a vector database, batched embeddings, source-version reconciliation, query/result caching, bounded chunk counts, model tiering, and retry/queue controls. For 50,000 requests/month with 2,000 input and 300 output tokens per request, Gemini 2.5 Flash pricing of `$0.15/M input` and `$0.60/M output` gives approximately 100M input and 15M output tokens, or `$15 + $9 = $24/month` before real tool, storage, or embedding costs. The strongest cost/latency lever is adaptive context compression to roughly 500-800 relevant tokens while retaining citations and preserving retrieval recall.
