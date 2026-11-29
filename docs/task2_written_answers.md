# Task 2 Engineering Answers

## Debug it

In [src/agent.py](../src/agent.py), a truncated response such as `{"answer":"stage 3a","status":"supported"` fails `json.loads` with `JSONDecodeError`. The validator records the exact parse/Pydantic error, sends a dedicated repair prompt, forbids invented evidence or `chunk_id`s, and permits two retries. Exhaustion produces a Pydantic-valid `error`, low-confidence, human-review response. Separately, `verify_citation_provenance` rejects citations not in the retrieved set and strips/downgrades them.

The immediate fix is to fail closed or repair with the original validation error. The underlying flaw is accepting provider text as an execution boundary; the safe design is structured generation plus parse/schema validation, bounded repair, provenance verification, and deterministic fallback.

## RAG vs. long-context vs. fine-tuning

For RAAPID HCC work, RAG is the default because HCC policy, chart evidence, and MEAT support change and every suggestion needs source provenance. Long context is useful for a small longitudinal chart bundle where chronology or cross-encounter ambiguity matters. It becomes expensive and less reliable as document counts grow. Fine-tuning should not encode volatile HCC rules or replace citations; it may stabilize response formatting or recurring organizational language after a stable audited dataset exists.

RAG plus persistent indexes wins as volume grows. Long context helps a bounded conflict-review or chart-summary workflow. Fine-tuning becomes viable mainly for formatting, not clinical judgment, and only after held-out coder/clinician validation. Prompt caching and retrieval should remain the primary controls.

## Cost and latency

Assume 50,000 summaries/month, 2,000 input tokens and 300 output tokens, Gemini 2.5 Flash at `$0.15/M input` and `$0.60/M output`.

- Input: `50,000 x 2,000 = 100M tokens x $0.15/M = $15`
- Output: `50,000 x 300 = 15M tokens x $0.60/M = $9`
- Estimated monthly LLM cost: `$24`, before real tools/storage/embedding fees

A warm provider call is plausibly 1-3 seconds; tool/repair activity may reach 3-5 seconds. The highest-leverage cost reduction is adaptive evidence compression: return roughly 500-800 highly relevant cited tokens instead of 2,000 while preserving citation recall. Prompt caching and model tiering are secondary controls.

## Failure-mode audit

1. **Retrieval miss or lexical false-positive:** [src/retrieval.py](../src/retrieval.py) combines coverage, BM25, optional embeddings, and fail-close thresholds. Empty or insufficient evidence short-circuits the provider and becomes `insufficient_evidence`.
2. **Tool timeout or infinite loop:** [src/tools.py](../src/tools.py) has timeout and deterministic simulation hooks. [src/agent.py](../src/agent.py) caps tool calls at three turns and separates timeout, provider, malformed, rate-limit, and max-turn outcomes.
3. **Hallucinated citation or schema drift:** Pydantic v2 validates every field and two repair retries handle malformed output. `verify_citation_provenance` rejects unknown IDs and downgrades the answer; unknown prompt versions and extra fields are rejected.

Human review remains the final control for low confidence, rule-outs, missing labs, conflicts, and payer/chart use.

## Evaluation approach

Use a held-out gold set reviewed by certified coders and clinicians. Judge code specificity and support, diagnosis chronology, negation, rule-outs, MEAT evidence, missing evidence, and whether each citation actually supports the claim. Primary metrics should include exact/specific-code correctness, MEAT-evidence precision/recall, unsupported-claim and hallucination rates, citation precision/recall, false-positive/negative HCC suggestions, abstention accuracy, and calibration (`confidence` versus adjudicated correctness).

Two independent coders should review disagreements, with a clinical adjudicator for the final label. LLM-as-a-judge can scale screening, but it must be calibrated against a stratified human-audited sample and should not be the sole gold standard. Report confidence intervals and failures by document/code category rather than a single average.

## Deployment call

Deploy tomorrow as an internal containerized FastAPI service behind private network access and OpenID/RBAC authentication. Use environment-only secrets, provider endpoints with a BAA and zero retention, an encrypted vector/document store, health/readiness probes, structured OpenTelemetry metrics and request IDs, canary routing, prompt/model configuration versioning, and immutable snapshot rollback.

Do not deploy this build to real PHI or payer submission as-is. First require HIPAA/security review, real PHI controls or approved de-identification, provider DPA/BAA, complete audit/retention controls, load testing, a clinically adjudicated evaluation set, alert thresholds, and clinician/coder approval. Outputs must remain advisory and never auto-submit claims or alter charts.
