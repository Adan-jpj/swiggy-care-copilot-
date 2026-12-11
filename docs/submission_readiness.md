# Submission readiness — final verification checklist

This repository is public on GitHub and the project is maintained on the `main` branch. The implementation covers Parts A–F, but this document intentionally distinguishes code that exists from results that have been rerun and verified with the required embedding model.

## Current verified repository state

- Public repository: `Adan-jpj/swiggy-care-copilot-`, branch `main`.
- The repository contains the integrated Part A–F implementation, data, models, reports, tests, and FastAPI app.
- GitHub history currently shows 15 commits on `main`, exceeding the 15-commit minimum. The initial integrated commit names Parts A through F; later commits document validation, MiniLM provenance, RAG evaluation, and report corrections. Confirm the complete messages in GitHub before submission.
- The shared embedding loader now uses only `all-MiniLM-L6-v2`. It raises an actionable error when the dependency or model cannot load; it no longer silently creates hash vectors.
- Previous conversation verified a successful local MiniLM load with a 384-dimensional output and a 33-test passing run. Those local results must be rerun against the exact current `main` revision after pulling the latest commits.

## Required before final submission

1. **Synchronize local code.** Run `git pull origin main` from the project directory before executing any training or report-generation command. Do not overwrite local work; if Git reports conflicts or local modifications, stop and resolve them first.
2. **Verify the strict encoder.** Run:
   ```powershell
   python -c "from src.embeddings import encode, get_embedding_backend; x=encode(['MiniLM verification']); print(get_embedding_backend(), x.shape)"
   ```
   Expected model name is `all-MiniLM-L6-v2` and shape is `(1, 384)`. A failure must be fixed; do not restore silent hash fallback.
3. **Part C and D results.** Completed. The MLP and RAG evaluations were regenerated using the strict `all-MiniLM-L6-v2` encoder. Both metric files were checked for the correct embedding backend.
4. **Verify dependent reports and artifacts.** Confirm the ticket/RAG reports reflect the regenerated MiniLM metrics and verify that the policy vector store uses the same MiniLM embedding model.
5. **Validate the agent and memory.** Re-run all 12 transcript turns and eight scenario checks using a fresh session after rebuilding the vector store. Confirm the required remembered order/customer facts, turn-6 recall, buffer cap, and tool-call rules from actual output.
6. **Refresh API evidence.** Start `uvicorn app:app --host 127.0.0.1 --port 8000` in one terminal, then run `python -m src.write_api_http_log` in another. Confirm the log contains three real HTTP request/response examples for each POST endpoint, invalid requests, and response times.
7. **Run tests.** Run `python -m unittest discover -s tests -v` and record the actual pass count. The earlier 33-test result was from the prior local state and is not asserted as a fresh run against this commit.
8. **Git history.** Verified: GitHub `main` contains 15 genuine, descriptive commits covering Parts A through F and subsequent project improvements.
9. **Final consistency review.** Confirm README, model card, monitoring triggers, versioning explanation, Responsible AI checklist, model registry, data files, and all reports agree with the final generated artifacts.

## Current MiniLM evaluation results

- The MLP was retrained and evaluated using the strict `all-MiniLM-L6-v2` encoder, achieving a test macro-F1 of 0.9833.
- RAG evaluation was regenerated using `all-MiniLM-L6-v2`: section and fixed chunking achieved hit@1 of 10/12, while keyword retrieval achieved hit@1 of 5/12.
- These results reflect the regenerated MiniLM evaluation and should be used when reporting the current model performance.

## Submission rule

Submit one public GitHub repository URL pointing to the `main` branch. The grader should not need a deployed service, notebook link, cloud account, or second repository. No grade or score can be guaranteed; final compliance depends on the regenerated artifacts and verified outputs listed above.
