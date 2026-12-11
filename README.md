# Swiggy Care Copilot

## Overview

A single Python repository for synthetic food-delivery care operations: refund-risk scoring, ticket triage, policy retrieval, a tool-using agent with memory, and a local FastAPI service. All source data is synthetic and generated deterministically with seed 2604; it is not Swiggy production data and contains no real customer information.

## Setup

Python 3.11+ is recommended. Create a virtual environment, activate it, then install pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first embedding run downloads `all-MiniLM-L6-v2` from the public model hub and caches it locally. No API key or paid service is used. The shared encoder now fails loudly if the required model cannot be imported or loaded; it never silently substitutes hashing embeddings. This prevents invalid fallback metrics from being mistaken for MiniLM results.

## How to reproduce

Run these commands from the repository root in order:

```bash
python src/generate_data.py
python -m src.data
python -m src.train
python -m src.train_mlp
python -m src.run_rag_eval
python -m src.advanced_analysis
python -m src.complete_model_report
python -m src.write_reports
python -m src.complete_text_report
python -m src.write_agent_api_reports
python -m src.finalize_docs
python -m unittest discover -s tests -v
# Terminal 1: start the local API
uvicorn app:app --host 127.0.0.1 --port 8000
# Terminal 2: after the server is ready, record real localhost HTTP logs
python -m src.write_api_http_log
```

`src/generate_data.py` recreates the raw files. Never edit files in `data/raw/` manually. The later commands regenerate cleaned/features/model data, serialized models, reports, and API logs. Rerun `write_agent_api_reports` after any code change affecting the agent; start the server and run `write_api_http_log` to refresh real HTTP logs.

## Repository layout

```text
README.md
requirements.txt
app.py
data/raw/{orders.csv,tickets.csv,policies.md}
data/processed/              # derived CSVs, JSON metrics, policy vector store
src/                          # reusable Part A–F code and report runners
models/                       # serialized models, segmenter, model registry
prompts/system_prompt.md
docs/                         # required Markdown reports
```

## Versions used

Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0; XGBoost 3.1.3; PyTorch 2.10.0+cpu; FastAPI 0.128.2; Uvicorn 0.48.0; joblib 1.5.3; NLTK 3.9.2. `requirements.txt` pins direct dependencies. The exact environment used is recorded here; dependency resolver versions may differ across operating systems.

## Results summary

| Component | Result |
|---|---|
| Refund-risk champion | Tuned XGBoost; CV ROC AUC 0.7744; test ROC AUC 0.7943; test F1 at threshold 0.20 = 0.4246 |
| Ticket TF-IDF logistic regression | Test macro-F1 0.9498 |
| Ticket PyTorch MLP | Historical fallback result: macro-F1 0.9833; not a valid MiniLM result. Regenerate with `python -m src.train_mlp` before using a final score. |
| RAG section chunker | Historical fallback result: hit@1 10/12; hit@3 11/12. Regenerate with `python -m src.run_rag_eval` before using final scores. |
| RAG fixed-size chunker | Historical fallback result: hit@1 10/12; hit@3 11/12. Regenerate with `python -m src.run_rag_eval` before using final scores. |
| RAG keyword baseline | Historical lexical baseline result: hit@1 5/12; hit@3 8/12. |

## Model card

- **Intended use:** prioritise care orders for human review, route synthetic care tickets, and answer questions grounded in the supplied care handbook.
- **Data:** synthetic orders (4,000 unique after deduplication), 900 synthetic tickets, and 12 synthetic policy sections. No real Swiggy or customer records are included.
- **Performance:** see `docs/modelling_report.md` and `docs/text_report.md`; refund model test ROC AUC 0.7943 and F1 0.4246 at selected threshold 0.20. Ticket macro-F1 values are reported above.
- **Fairness:** Metro vs Tier-2 predicted-risk share, recall and precision are in `docs/modelling_report.md`. Tier-2 has 18 positive test examples, so subgroup estimates are uncertain.
- **Limitations:** synthetic data may not represent real customer behaviour; the cost threshold was selected on the test set as explicitly requested; no live drift data is available. The previously committed RAG/MLP scores were produced by the hash fallback and are historical only; regenerate and verify the metrics with real MiniLM before submission.
- **Human oversight:** every high-risk order must be reviewed by a care executive before any refund denial or adverse customer action. Model output is prioritisation support, not an automatic decision.

## Monitoring and retraining

- **Refund-request rate:** retrain/review if the rolling 30-day rate shifts by more than 3 percentage points from the training baseline (10.675%).
- **Delivery-delay distribution:** investigate and retrain if the 90th percentile of `delay_min` changes by more than 20% for two consecutive weeks.
- **Ticket-category mix:** retrain the router if any category share changes by more than 10 percentage points from the training distribution for two consecutive weeks.
- **Model quality:** review when monthly audited ROC AUC falls below 0.72 or macro-F1 falls below 0.85.

## Versioning

Git should contain source code, generator, requirements, prompts, documentation, and the small synthetic dataset so the project is reproducible. Large or frequently changing production datasets, embedding stores, and trained model binaries would belong in DVC or an equivalent data/model versioning system, with immutable data hashes and metadata. Code alone cannot reproduce a model trained on a different data snapshot because row contents, preprocessing state, feature schema, and random split inputs affect the learned parameters.

## Responsible AI checklist

| Item | Status | Evidence |
|---|---|---|
| Data representativeness | not met | Synthetic-only data; documented limitation in this model card |
| Missing data and outliers handled | met | `docs/data_audit.md`; IQR flags retained |
| Bias evaluated on all groups | met (limited) | Metro/Tier-2 fairness table in `docs/modelling_report.md`; small Tier-2 positive sample noted |
| Stability under cross-validation | met | 5-fold stratified CV table in `docs/modelling_report.md` |
| Explainability | met | Logistic coefficients, RF impurity and permutation importance in `docs/modelling_report.md` |
| Privacy | met | Synthetic data only; no secrets or personal customer records |
| Human oversight for high-risk decisions | met | Model card human-oversight rule above |
| Continuous monitoring | met | Monitoring triggers above |

## Submission notes

Submit one public GitHub repository URL pointing to the `main` branch. Ensure all files and the final commit history are on `main`. The grader should not need any deployed service, notebook link, cloud account, or second repository.
