# Prompt v1 to v2

## v1 baseline

The baseline instructs the model to answer from supplied context and cite sources. It does not define an abstention policy or fully prohibit parametric knowledge.

## v2 hardened changes

- **Zero-parametric-knowledge rule:** Replaces a general RAG instruction with an explicit ban on facts outside retrieved chunks. Prevents parametric answers and unsupported clinical claims.
- **Explicit abstention rules:** Requires refusal or partial evidence for out-of-corpus, ambiguous, rule-out, and missing-lab questions. Prevents guessed diagnoses and invented laboratory values.
- **Exact JSON and citation rules:** Defines schema-only output, inline `[chunk_id]` markers, and provenance fields. Prevents free-text output, partial JSON, unexpected fields, and fake citations.
- **Strict tool-result handling:** Limits tool use to the declared tool contract and separates tool outcomes from unsourced clinical facts. Prevents tool data from becoming unsupported clinical evidence.
- **Confidence and human-review rules:** Requires missing-information reporting and forces human review outside fully supported high-confidence answers. Prevents silent uncertainty and unsupported clinical action.
- **Unconfirmed-diagnosis handling:** Treats rule-out and suspected language as unconfirmed unless the corpus confirms it. Prevents converting differential diagnoses into established diagnoses.
- **Failure disclosure:** Requires low-confidence or error responses for tool, provider, or repair failures. Prevents silent fallback answers after unreliable processing.
