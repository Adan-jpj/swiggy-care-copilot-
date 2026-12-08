# Submission readiness — read before uploading

This repository contains the integrated Parts A–F implementation and generated local artifacts. It is **not yet safe to describe as a guaranteed full-marks submission** because two rubric requirements need work outside this offline build environment.

## Required before final submission

1. Install `requirements.txt` on a machine with internet access and ensure `sentence-transformers` successfully downloads `all-MiniLM-L6-v2`. The current container had no network access and used the explicit deterministic 384-dimensional hash fallback. Rerun `python -m src.train_mlp`, `python -m src.run_rag_eval`, `python -m src.write_reports`, `python -m src.complete_text_report`, `python -m src.finalize_docs`, and refresh the API logs. Re-select `MIN_SCORE` from the real MiniLM in-scope/out-of-scope score distributions and update `src/llm.py`.
2. The assignment requires at least 15 descriptive commits across the submission window, with each Part A–F named in commit messages. The provided Git history starts with the integrated project snapshot; continue making genuine commits as you validate and improve the project. Do not backdate or fabricate commit history.
3. Create a public GitHub repository, push this project to the `main` branch, and verify that the one submitted URL opens the `main` branch. No repository URL has been created or pushed by this local build.
4. Re-run `python -m unittest discover -s tests -v` after the MiniLM refresh and after any code changes. Confirm the `/ask` transcript and `docs/api_log.md` match the final implementation.

## Verified in this local build

- Synthetic raw data generated with the supplied seed; 4,080 raw order rows and 900 tickets.
- Cleaned orders: 4,000 rows, no missing cells, unique order IDs.
- TF-IDF ticket classifier exceeds the required 0.85 test macro-F1 and passes the required late-delivery phrase.
- Refund-risk model artifacts v1/v2, segmenter, ticket models, policy store and API logs exist.
- All 8 local acceptance tests pass.
- `predict_one` and `predict_batch` agree to within 1e-9 on the first 20 orders.
- Local FastAPI server was started and real localhost HTTP requests were logged.
