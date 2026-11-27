# Project boundaries

- CLI plus .env/YAML only; Streamlit is optional future work.
- Do not import or depend on MathStudyAgent at runtime.
- Never modify source evidence or consume pending independent gold during development.
- Tests, lint, typing and the 54-case identity replay gate are required for retrieval changes.
- Keep credentials, full textbooks, databases and local evidence out of Git.
- Do not claim fresh API accuracy or live latency from stored-score replay.

- Use LF text endings. Preserve the source snapshot hashes and document every extraction-only behavior change.
- Independent runs require per-case human review notes and a code/config/corpus/gold preregistration receipt.
- Pure lexical retrieval is not the historical AI+FTS baseline; do not relabel metrics.
