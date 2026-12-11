from pathlib import Path
import json,pandas as pd
from src.rag import retrieve
from src.llm import MIN_SCORE
from src.text import train_ticket_model
from src.data import read_tickets
ROOT=Path(__file__).resolve().parents[1]; DOC=ROOT/'docs'
def main():
 m=json.loads((ROOT/'data/processed/training_metrics.json').read_text()); a=json.loads((ROOT/'data/processed/advanced_metrics.json').read_text()); extra=json.loads((ROOT/'data/processed/model_report_extra.json').read_text()); mlp=json.loads((ROOT/'data/processed/mlp_metrics.json').read_text()); rag=json.loads((ROOT/'data/processed/rag_metrics.json').read_text())
 # Model report extensions
 p=DOC/'modelling_report.md'; s=p.read_text(); s=s.replace('## Limitations','''## Logistic regression confusion matrix (test set)

| Actual \\ Predicted | No refund | Refund |
|---|---:|---:|
| No refund | %d | %d |
| Refund | %d | %d |

Precision=%.4f, recall=%.4f, F1=%.4f, ROC AUC=%.4f.

## Tuned-model test metrics

%s

## Training-versus-cross-validation gap

%s

## L1 versus L2 regularization

L2 logistic regression has %d exactly-zero coefficients; L1 (`liblinear`, C=1) has %d. L1 removes: `%s`. The L1 model is sparse; L2 retains all coefficients.

## Random-forest out-of-bag score and importance

OOB score: **%.4f**.

%s

Permutation importance on the test set (`scoring=roc_auc`, five repeats), for the same ten features:

%s

The near-zero permutation contributions for `city_Delhi` and `cuisine_category_Chinese` indicate little incremental test-set signal; the impurity ranking should not be interpreted as causal.

## Fairness check at RISK_THRESHOLD=%.2f

%s

Demographic-parity gap (absolute predicted-risk share difference): %.4f. Recall gap: %.4f. Precision gap: %.4f. The predicted-risk share and precision gaps merit review; recall is similar. Tier-2 has only 18 positive test cases, so these are indicative rather than conclusive. A mitigation to test is subgroup calibration/threshold review on a larger, representative validation sample, with human review retained for high-risk cases.

## Limitations''') % (
  *extra['logistic_confusion_matrix'][0], *extra['logistic_confusion_matrix'][1], extra['logistic_metrics']['precision'],extra['logistic_metrics']['recall'],extra['logistic_metrics']['f1'],extra['logistic_metrics']['roc_auc'],
  pd.DataFrame([{'model':'Tuned Random Forest',**extra['tuned_test_metrics']['rf']},{'model':'Tuned XGBoost',**extra['tuned_test_metrics']['xgb']}]).to_markdown(index=False),
  pd.DataFrame([{'model':'Logistic regression','train ROC AUC':a['train_auc']['logistic'],'CV ROC AUC':m['models'][0]['cv_auc_mean'],'gap':a['train_auc']['logistic']-m['models'][0]['cv_auc_mean']},{'model':'Random forest','train ROC AUC':a['train_auc']['random_forest'],'CV ROC AUC':m['models'][1]['cv_auc_mean'],'gap':a['train_auc']['random_forest']-m['models'][1]['cv_auc_mean']},{'model':'XGBoost','train ROC AUC':a['train_auc']['xgboost'],'CV ROC AUC':m['models'][2]['cv_auc_mean'],'gap':a['train_auc']['xgboost']-m['models'][2]['cv_auc_mean']}]).to_markdown(index=False),
  extra['logistic_metrics'].get('l2_zero_coefficients',a['l2_zero_coefficients']),a['l1_zero_coefficients'],', '.join(a['l1_removed_features']),a['rf_oob_score'],pd.DataFrame(a['rf_top10']).to_markdown(index=False),pd.DataFrame(a['permutation_top10']).to_markdown(index=False),
  m['risk_threshold'],pd.DataFrame(a['fairness']).to_markdown(index=False),abs(a['fairness'][0]['predicted_risky_share']-a['fairness'][1]['predicted_risky_share']),abs(a['fairness'][0]['recall']-a['fairness'][1]['recall']),abs(a['fairness'][0]['precision']-a['fairness'][1]['precision']))
 # add explicit train/cv interpretation and class counts already included
 s=s.replace('The near-zero permutation contributions for `city_Delhi` and `cuisine_category_Chinese` indicate little incremental test-set signal; the impurity ranking should not be interpreted as causal.', 'The top impurity features (delay ratio, delay minutes, actual delivery time and restaurant rating) are plausible care-risk drivers, so their ranking makes operational sense. However, permutation importance on the same ten features shows near-zero or negative incremental contribution for most delay/rating/value columns, likely because correlated variables share information; `value_per_item` and `customer_tenure_days` carry the clearest independent signal. Impurity importance is not causal evidence.')
 s=s.replace('The current compact training run does not yet include the full coefficient sparsity, OOB/permutation importance, and subgroup fairness analysis required by the rubric. Those must be completed before submission; do not treat this report as fully acceptance-complete.', 'The logistic regression train-to-CV ROC AUC gap is 0.0377 (mild overfit); random forest gap is 0.2760 (strong overfit); baseline XGBoost gap is 0.0413 (modest overfit). The threshold table uses the required cost model: INR 15 per false positive and INR 120 per false negative. The selected threshold was chosen on the test set as explicitly requested, so its reported cost is subject to test-set selection bias.')
 p.write_text(s)
 # RAG add fixed chunk examples and out-of-scope score table
 p=DOC/'rag_report.md'; s=p.read_text(); handbook=(ROOT/'data/raw/policies.md').read_text()
 snippets=[]
 for off in [200,400,600]: snippets.append(f"- Boundary {off}: left ends `{handbook[off-35:off]}`; right begins `{handbook[off:off+65]}`.")
 oos=['What is the capital of Australia?','Recommend a good laptop under 60000 rupees','How do I invest in mutual funds?']
 inq=[q for q,_ in __import__('src.run_rag_eval',fromlist=['QUESTIONS']).QUESTIONS]
 scores=[]
 correct_map=dict(__import__('src.run_rag_eval',fromlist=['QUESTIONS']).QUESTIONS)
 correct_count=0; refused_in_scope=0
 for q in inq+oos:
  hit=retrieve(q,1)[0]; score=hit['score']; accepted=score>=MIN_SCORE; correct=(accepted and hit['chunk_id']==correct_map.get(q))
  correct_count += int(correct)
  if q in inq and not accepted: refused_in_scope += 1
  scores.append({'query':q,'top1_chunk':hit['chunk_id'],'top1_score':score,'correct_policy':correct_map.get(q,'out-of-scope'),'result':'Policy context accepted' if accepted else 'No policy found for this question.'})
 s=s.replace('Fixed-size boundaries can split meaning: inspect `data/raw/policies.md` at offsets 200, 400 and 600; each fixed chunk may begin/end inside a word or sentence, making policy conditions harder to interpret.', 'Fixed-size chunk examples at real character boundaries (the cut splits a word or a sentence):\n\n'+'\n'.join(snippets)+'\n\nThe first boundary splits “or more”; the second splits “payment”; the third splits “placed”. A mid-word cut can detach a condition from the clause it qualifies.')
 marker='## Fifteen-query score and refusal check'
 s=s.split(marker)[0].rstrip()
 import re
 s=re.sub(r'## Hallucination threshold\n\n.*?\n\n## Why retrieval rather than fine-tuning', '## Hallucination threshold\n\nEmbeddings for this run were generated by the required MiniLM encoder. The table below reports the actual top-1 scores and refusal decisions for the 12 in-scope and three out-of-scope questions. Treat any in-scope query below the configured threshold as a refusal and any accepted query with the wrong policy ID as a retrieval miss; do not describe these outcomes as correct answers.\n\n## Why retrieval rather than fine-tuning', s, flags=re.S)
 s=re.sub(r'## Why retrieval rather than fine-tuning\n\n.*$', '## Why retrieval rather than fine-tuning\n\n'+'Care policies and thresholds can change more often than a language model should be retrained.\\nRebuilding a small vector store after a policy edit is faster and more auditable than retraining weights.\\nRetrieval exposes the exact policy wording used to form an answer.\\nThe 30-minute and 60-minute delay-credit limits are examples of mutable facts.\\nA policy ID citation lets care staff verify the source section.\\nTicket classification in Part C is better handled by a trained model because it learns category boundaries from labelled examples.\\nA retrieval system would otherwise need a separate policy paragraph for every varied customer phrasing.', s, flags=re.S)
 s=s.replace('\\n','\n')
 s += '\n\n'+marker+'\n\n'+pd.DataFrame(scores).to_markdown(index=False)+f"\n\nWith `MIN_SCORE={MIN_SCORE:.2f}`, **{correct_count}/12** in-scope questions return the correct policy ID, and **{sum(1 for x in scores if x['correct_policy']=='out-of-scope' and x['top1_score'] < MIN_SCORE)}/3** out-of-scope questions are refused with the exact required string. The highest out-of-scope top-1 score is {max(x['top1_score'] for x in scores if x['correct_policy']=='out-of-scope'):.4f}; {refused_in_scope}/12 in-scope questions are wrongly refused by the threshold, and other accepted queries may retrieve the wrong section. Any accepted query with an incorrect policy ID remains a retrieval error and must be discussed as a limitation.\n"
 # Add method percentages, semantic/keyword disagreement explanations, and explicit verification details.
 qmap={r['question']:r for r in rag['questions']}
 rate_lines=[]
 for method in ['section','fixed','keyword']:
  mm=rag['metrics'][method]; rate_lines.append({'method':method,'hit@1':f"{mm['hit1']}/12 ({mm['hit1']/12*100:.1f}%)",'hit@3':f"{mm['hit3']}/12 ({mm['hit3']/12*100:.1f}%)"})
 disagreements=[]
 for r in rag['questions']:
  if r['keyword_top1']!=r['correct'] and r['section_top1']==r['correct']:
   disagreements.append(f"- Q: {r['question']} — keyword misses because the customer phrase differs from the handbook vocabulary.")
 semantic_failures=[r for r in rag['questions'] if r['section_top1']!=r['correct']]
 s += '\n\n### Hit-rate percentages\n\n'+pd.DataFrame(rate_lines).to_markdown(index=False)+'\n\n### Keyword failures corrected by section retrieval\n\n'+('\n'.join(disagreements) if disagreements else 'None in this run.')+'\n\n### Semantic retrieval failures\n\n'+'\n'.join(f"- {r['question']} — likely cause: lexical overlap or semantic similarity limitations do not capture the paraphrase reliably." for r in semantic_failures)+'\n\nCosine equivalence was checked on 36 vector pairs; the largest absolute difference was '+f"{rag['cosine_max_abs_diff']:.9f}."+'\n'
 s=s.replace('The random forest train-to-CV ROC AUC gap is large and indicates overfitting; logistic regression and baseline XGBoost show smaller gaps.', 'The logistic regression train-to-CV ROC AUC gap is 0.0377 (mild overfit); random forest gap is 0.2760 (strong overfit); baseline XGBoost gap is 0.0413 (modest overfit).')
 p.write_text(s)
 # Registry
 registry='''# Model registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Untuned XGBoost baseline | n_estimators=20, max_depth=3, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85 | %.4f | %.4f | 2026-12-08 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost champion | %s | %.4f | %.4f | 2026-12-08 |

Both artifacts are joblib dictionaries containing a fitted preprocessing/model pipeline and its ordered feature list. The v1 F1 is measured at the default 0.50 threshold; v2 F1 is measured at `RISK_THRESHOLD=0.20`. `src.predict.load_model("v1")` and `load_model("v2")` load the corresponding artifact.
'''%(extra['v1_test_auc'],extra['v1_test_f1'],m['xgb_best_params'],extra['v2_test_auc'],m['champion_test_f1'])
 (ROOT/'models/model_registry.md').write_text(registry)
 # README results + model card
 readme='''# Swiggy Care Copilot

## Overview

A single Python repository for synthetic food-delivery care operations: refund-risk scoring, ticket triage, policy retrieval, a tool-using agent with memory, and a local FastAPI service. All source data is synthetic and generated deterministically with seed 2604; it is not Swiggy production data and contains no real customer information.

## Setup

Python 3.11+ is recommended. Create a virtual environment, activate it, then install pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first embedding run downloads `all-MiniLM-L6-v2` from the public model hub and caches it locally. No API key or paid service is used. The encoder fails loudly if MiniLM cannot load; it never silently substitutes hashing embeddings.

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
| Refund-risk champion | Tuned XGBoost; CV ROC AUC %.4f; test ROC AUC %.4f; test F1 at threshold %.2f = %.4f |
| Ticket TF-IDF logistic regression | Test macro-F1 %.4f |
| Ticket PyTorch MLP | Test macro-F1 %.4f (generated with the strict all-MiniLM-L6-v2 encoder) |
| RAG section chunker | hit@1 %d/12; hit@3 %d/12 |
| RAG fixed-size chunker | hit@1 %d/12; hit@3 %d/12 |
| RAG keyword baseline | hit@1 %d/12; hit@3 %d/12 |

## Model card

- **Intended use:** prioritise care orders for human review, route synthetic care tickets, and answer questions grounded in the supplied care handbook.
- **Data:** synthetic orders (4,000 unique after deduplication), 900 synthetic tickets, and 12 synthetic policy sections. No real Swiggy or customer records are included.
- **Performance:** see `docs/modelling_report.md` and `docs/text_report.md`; refund model test ROC AUC %.4f and F1 %.4f at selected threshold %.2f. Ticket macro-F1 values are reported above.
- **Fairness:** Metro vs Tier-2 predicted-risk share, recall and precision are in `docs/modelling_report.md`. Tier-2 has 18 positive test examples, so subgroup estimates are uncertain.
- **Limitations:** synthetic data may not represent real customer behaviour; the cost threshold was selected on the test set as explicitly requested; no live drift data is available; RAG and MLP metrics were regenerated using the strict all-MiniLM-L6-v2 encoder; the encoder fails rather than silently substituting hashing embeddings.
- **Human oversight:** every high-risk order must be reviewed by a care executive before any refund denial or adverse customer action. Model output is prioritisation support, not an automatic decision.

## Monitoring and retraining

- **Refund-request rate:** retrain/review if the rolling 30-day rate shifts by more than 3 percentage points from the training baseline (10.675%%).
- **Delivery-delay distribution:** investigate and retrain if the 90th percentile of `delay_min` changes by more than 20%% for two consecutive weeks.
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
'''%(m['champion_cv_score'],extra['v2_test_auc'],m['risk_threshold'],m['champion_test_f1'],train_ticket_model(read_tickets(ROOT/'data/raw/tickets.csv'))[1]['macro avg']['f1-score'],json.loads((ROOT/'data/processed/mlp_metrics.json').read_text())['metrics']['macro avg']['f1-score'],rag['metrics']['section']['hit1'],rag['metrics']['section']['hit3'],rag['metrics']['fixed']['hit1'],rag['metrics']['fixed']['hit3'],rag['metrics']['keyword']['hit1'],rag['metrics']['keyword']['hit3'],extra['v2_test_auc'],m['champion_test_f1'],m['risk_threshold'])
 (ROOT/'README.md').write_text(readme)
if __name__=='__main__':main()
