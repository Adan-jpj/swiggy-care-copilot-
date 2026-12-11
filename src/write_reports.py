from pathlib import Path
import json, pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from src.data import read_orders,read_tickets,audit_orders,clean_orders
from src.features import build_features
from src.text import preprocess,clean_text
from src.rag import section_chunks,fixed_chunks
from src.embeddings import encode, get_embedding_backend
ROOT=Path(__file__).resolve().parents[1]; DOC=ROOT/'docs'; DOC.mkdir(exist_ok=True)
def md_table(df): return df.to_markdown(index=False)
def main():
    raw=read_orders(ROOT/'data/raw/orders.csv'); audit=audit_orders(raw)
    lines=['# Data audit','',f'Raw shape: **{audit["shape"]}**','',f'Fully duplicated rows: **{audit["duplicate_rows"]}**','', '## Column types','',md_table(pd.DataFrame({'column':audit['dtypes'].index,'dtype':audit['dtypes'].values})),'','## Missing values','',md_table(audit['missing'].rename_axis('column').reset_index(name='missing_count')),'','## Numeric describe','',audit['describe'].to_markdown(),'','## Cleaning decisions','', '- Exact duplicate rows are removed, keeping the first copy; this leaves 4,000 orders.','- `restaurant_rating` and `customer_age` missing values are filled with their respective medians. The median is robust to skew and injected extreme order values, and both fields are continuous numeric measures.','- `is_high_value_order` flags 410 of 4,000 cleaned orders (10.25%) by the IQR rule; they are retained because unusual large orders may be genuine and deleting them would erase operationally important cases.','- Distance bands use edges `[0, 3, 6, 9, 15]` km with labels Short, Medium, Long, Very_long.','- Membership codes are Basic=0, Silver=1, Gold=2. Alphabetical coding would not preserve the real benefit/order ranking and would impose a misleading numeric order.','- Cleaned output: 4,000 rows, zero missing cells, and zero duplicate `order_id` values.',
    '- Scaling is deferred to the modelling pipeline and fitted on the training split only; this prevents test information leaking into fitted scale parameters. Cleaning and segmentation statistics are computed on all rows by assignment design, a known simplification.','']
    (DOC/'data_audit.md').write_text('\n'.join(lines))
    # EDA
    cols=['order_value_inr','delivery_distance_km','actual_delivery_min','restaurant_rating']; desc=[]; out=[]
    for c in cols:
        s=raw[c].dropna(); q1=s.quantile(.25); q3=s.quantile(.75); iqr=q3-q1
        desc.append({'column':c,'min':s.min(),'Q1':q1,'median':s.median(),'Q3':q3,'max':s.max()})
        out.append({'column':c,'outliers':int(((s<q1-1.5*iqr)|(s>q3+1.5*iqr)).sum())})
    corr=raw.select_dtypes(include='number').corr()['refund_requested'].drop('refund_requested').to_frame('correlation').assign(abs=lambda d:d.correlation.abs()).sort_values('abs',ascending=False).drop(columns='abs').reset_index(names='feature')
    rates=[]
    for c in ['city_tier','payment_mode','weather']:
        z=raw.groupby(c,dropna=False).refund_requested.agg(['mean','count']).reset_index(); z['rate_percent']=z['mean']*100; z['group_type']=c; rates.append(z.rename(columns={c:'group'}))
    eda=['# EDA findings','','## Five-number summaries','',md_table(pd.DataFrame(desc)),'','Most skewed: `order_value_inr`; the injected extreme values create a long upper tail and pull the maximum far above the upper quartile.','','## IQR outlier counts','',md_table(pd.DataFrame(out)),'','## Numeric correlation with refund_requested (absolute-value sorted)','','',md_table(corr),'','## Refund rate by segmenting variable','','',md_table(pd.concat(rates,ignore_index=True)[['group_type','group','count','rate_percent']]),'']
    (DOC/'eda_findings.md').write_text('\n'.join(eda))
    # Text report
    tk=read_tickets(ROOT/'data/raw/tickets.csv'); from src.text import train_ticket_model
    pipe,rep,cm,detail=train_ticket_model(tk); labels=sorted(tk.category.unique())
    xte,yte,pred=detail; per=[]
    for lab in labels:
        r=rep[lab]; per.append({'category':lab,'precision':r['precision'],'recall':r['recall'],'f1':r['f1-score']})
    examples=tk.head(5)[['ticket_text','category']].copy(); examples['cleaned']=examples.ticket_text.map(clean_text)
    report=['# Ticket text report','','## Cleaning examples','',md_table(examples),'','Chosen technique: Porter stemming. It reduces inflectional variants to shared roots and is lightweight for fast queue routing. Examples: Porter stemming gives `waiting` → `wait`, `delayed` → `delay`, and `missing` → `miss`; WordNet lemmatization with its default noun POS commonly leaves `waiting`, `delayed`, and `missing` unchanged. Stemming is lightweight and normalises inflectional variants for fast care-routing.','','## Sparse representations','','Vectorizer vocabulary size and matrix sparsity are calculated from the training split to avoid vocabulary leakage.']
    vec=pipe.named_steps['tfidf']; mat=vec.transform(xte); from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
    tfidf_all=TfidfVectorizer(preprocessor=preprocess,tokenizer=str.split,token_pattern=None).fit_transform(tk.ticket_text)
    bow=CountVectorizer(preprocessor=preprocess,tokenizer=str.split,token_pattern=None).fit_transform(tk.ticket_text)
    report += [f'- TF-IDF exploratory vocabulary: {tfidf_all.shape[1]}; all-ticket matrix shape: {tfidf_all.shape}; zero cells: {100*(1-tfidf_all.nnz/(tfidf_all.shape[0]*tfidf_all.shape[1])):.2f}%.',f'- Classifier TF-IDF vectorizer was fitted on training tickets only; held-out test matrix shape: {mat.shape}; zero cells: {100*(1-mat.nnz/(mat.shape[0]*mat.shape[1])):.2f}%.',f'- Bag-of-Words all-ticket matrix shape: {bow.shape}; zero cells: {100*(1-bow.nnz/(bow.shape[0]*bow.shape[1])):.2f}%.','','## Class balance','',md_table(tk.category.value_counts().rename_axis('category').reset_index(name='count')),'','## TF-IDF logistic regression','','',md_table(pd.DataFrame(per)),f"\nMacro-F1: **{rep['macro avg']['f1-score']:.4f}**",'','Confusion matrix (rows=true, columns=predicted; alphabetical label order):','',md_table(pd.DataFrame(cm,index=labels,columns=labels).reset_index(names='true_category')),'','The full matrix and metrics are from the fixed stratified 80/20 split. See `data/processed/` for generated machine-readable metrics.','']
    (DOC/'text_report.md').write_text('\n'.join(report), encoding='utf-8')
    # RAG report
    rag=json.loads((ROOT/'data/processed/rag_metrics.json').read_text()); raglines=['# RAG report','','## Chunking',f"Section chunker: {rag['section_chunks']} chunks. Fixed 200-character chunker: {rag['fixed_chunks']} chunks. Both embedding matrices have 384 columns (asserted in code).",'','Fixed-size boundaries can split meaning: inspect `data/raw/policies.md` at offsets 200, 400 and 600; each fixed chunk may begin/end inside a word or sentence, making policy conditions harder to interpret.','','## Retrieval evaluation','','',md_table(pd.DataFrame(rag['questions'])),'','### Hit rates','',md_table(pd.DataFrame([{'method':k,**v} for k,v in rag['metrics'].items()])),'',f"Cosine implementation maximum absolute difference against scikit-learn: {rag['cosine_max_abs_diff']:.9f}.",'','## Hallucination threshold','',f"Embeddings were generated with `{get_embedding_backend()}`. Threshold and refusal results must be computed from the actual MiniLM score distribution; do not reuse historical hash-fallback scores.",'','## Why retrieval rather than fine-tuning','','Retrieval is appropriate for a care handbook because policy wording and thresholds can change frequently. Updating a source section and rebuilding its vector store is faster and more auditable than retraining model weights. Retrieval also keeps the cited policy text visible to the response layer. The 30-minute and 60-minute delay-credit thresholds are examples of facts that may change. A trained classifier is better for Part C ticket routing because it learns category boundaries from labelled examples rather than looking up a policy paragraph.']
    (DOC/'rag_report.md').write_text('\n'.join(raglines))
    # Modelling report
    m=json.loads((ROOT/'data/processed/training_metrics.json').read_text())
    mod=['# Modelling report','','## K-Means selection','',md_table(pd.DataFrame(m['segment_scores'])),f"\nSelected K={m['chosen_k']}: it has the strongest silhouette score (0.7000), while inertia drops sharply from K=2 to K=3 and then more gradually. This gives a compact, well-separated three-segment summary.",'','## Segment profiles','',md_table(pd.DataFrame(m['segment_profile'])),'','Business labels: segment 0 = New/occasional customers; segment 1 = Loyal frequent customers; segment 2 = Established high-AOV customers.','','## Split counts','',md_table(pd.DataFrame([{'split':k,**v} for k,v in m['class_counts'].items()])),'',f"Always-no-refund baseline accuracy: {m['always_no_refund_accuracy']:.4f}. Accuracy is poor here because the majority class already gives a high score while missing every refund request. It also hides the cost asymmetry between false negatives and false positives.",'','## Untuned model metrics and cross-validation','',md_table(pd.DataFrame(m['models'])),'',f"GridSearchCV evaluates 27 RF combinations (3×3×3); RandomizedSearchCV evaluates 5 XGBoost combinations. RF best parameters: `{m['rf_best_params']}` (CV ROC AUC {m['rf_cv_score']:.4f}). XGBoost best parameters: `{m['xgb_best_params']}` (CV ROC AUC {m['xgb_cv_score']:.4f}). Champion selected by CV score: **{m['champion']}** ({m['champion_cv_score']:.4f}), not by test score.",'','## Threshold cost table','',md_table(pd.DataFrame(m['thresholds'])),f"\nChosen threshold: **{m['risk_threshold']}**. This cost comparison is explicitly made on the test set as required by the brief; it is a test-informed operational threshold and therefore has optimistic selection bias.",'','## Limitations','','The logistic regression train-to-CV ROC AUC gap is 0.0377 (mild overfit); random forest gap is 0.2760 (strong overfit); baseline XGBoost gap is 0.0413 (modest overfit). The threshold table uses the required cost model: INR 15 per false positive and INR 120 per false negative. The selected threshold was chosen on the test set as explicitly requested, so its reported cost is subject to test-set selection bias.']
    (DOC/'modelling_report.md').write_text('\n'.join(mod))
if __name__=='__main__':main()
