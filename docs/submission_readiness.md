# Submission readiness — final verification checklist

This repository is public on GitHub and the project is maintained on the `main` branch. The implementation covers Parts A–F, but this document intentionally distinguishes code that exists from results that have been rerun and verified with the required embedding model.

## Current verified repository state

- Public repository: `Adan-jpj/swiggy-care-copilot-`, branch `main`.
- The repository contains the integrated Part A–F implementation, data, models, reports, tests, and FastAPI app.
- GitHub history currently shows 16 commits on `main`, exceeding the 15-commit minimum. The initial integrated commit names Parts A through F; later commits document validation, MiniLM provenance, RAG evaluation, and report corrections. Confirm the complete messages in GitHub before submission.
- The shared embedding loader now uses only `all-MiniLM-L6-v2`. It raises an actionable error when the dependency or model cannot load; it no longer silently creates hash vectors.
- Previous conversation verified a successful local MiniLM load with a 384-dimensional output and a 33-test passing run. Those local results must be rerun against the exact current `main` revision after pulling the latest commits.

## Required before final submission

1. **Synchronize local code.** Run `git pull origin main` from the project directory before executing any training or report-generation command. Do not overwrite local work; if Git reports conflicts or local modifications, stop and resolve them first.
2. **Verify the strict encoder.** Run:
   ```powershell
   python -c "from src.embeddings import encode, get_embedding_backend; x=encode(['MiniLM verification']); print(get_embedding_backend(), x.shape)"
   ```
   Expected model name is `all-MiniLM-L6-v2` and shape is `(1, 384)`. A failure must be fixed; do not restore silent hash fallback.
3. **Regenerate Part C and D results.** Run `python -m src.train_mlp` and `python -m src.run_rag_eval`. Inspect `data/processed/mlp_metrics.json` and `data/processed/rag_metrics.json`; verify each records the real MiniLM backend. The previous macro-F1 and retrieval scores in the committed reports were generated with the fallback and must not be presented as MiniLM results.
4. **Refresh dependent reports and artifacts.** Rebuild the ticket/RAG reports and policy vector store from the newly generated metrics. Check that no generated report reintroduces fallback scores or claims a MiniLM evaluation that was not run.
5. **Validate the agent and memory.** Re-run all 12 transcript turns and eight scenario checks using a fresh session after rebuilding the vector store. Confirm the required remembered order/customer facts, turn-6 recall, buffer cap, and tool-call rules from actual output.
6. **Refresh API evidence.** Start `uvicorn app:app --host 127.0.0.1 --port 8000` in one terminal, then run `python -m src.write_api_http_log` in another. Confirm the log contains three real HTTP request/response examples for each POST endpoint, invalid requests, and response times.
7. **Run tests.** Run `python -m unittest discover -s tests -v` and record the actual pass count. The earlier 33-test result was from the prior local state and is not asserted as a fresh run against this commit.
8. **Finish Git history.** Reach at least 15 genuine, descriptive commits on `main`, with commit messages naming each Part A, B, C, D, E, and F. Do not create empty or artificial commits.
9. **Final consistency review.** Confirm README, model card, monitoring triggers, versioning explanation, Responsible AI checklist, model registry, data files, and all reports agree with the final generated artifacts.

## Historical results that must not be reused as final MiniLM metrics

- The previously committed MLP macro-F1 of 0.9833 came from the deterministic hash fallback.
- The previously committed RAG hit rates (section/fixed 10/12 and keyword 5/12 at hit@1) and the old `MIN_SCORE` analysis came from the hash fallback.
- These are retained as historical context only. They are not evidence that the MiniLM-specific rubric criteria have passed.

## Submission rule

Submit one public GitHub repository URL pointing to the `main` branch. The grader should not need a deployed service, notebook link, cloud account, or second repository. No grade or score can be guaranteed; final compliance depends on the regenerated artifacts and verified outputs listed above.
