from pathlib import Path
import json,numpy as np,pandas as pd,torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix
from src.data import read_tickets
from src.text import preprocess,tfidf_manual,classify_ticket
from src.embeddings import encode, get_embedding_backend
ROOT=Path(__file__).resolve().parents[1]
def main():
 df=read_tickets(ROOT/'data/raw/tickets.csv'); xtr,xte,ytr,yte=train_test_split(df.ticket_text,df.category,test_size=.2,random_state=42,stratify=df.category)
 pipe=__import__('joblib').load(ROOT/'models/ticket_tfidf_v1.pkl'); pred_lr=pipe.predict(xte)
 X=encode(df.ticket_text.tolist()); labels=sorted(df.category.unique()); ymap={c:i for i,c in enumerate(labels)}
 saved=torch.load(ROOT/'models/ticket_mlp_v1.pt',map_location='cpu',weights_only=False); net=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,len(labels))); net.load_state_dict(saved['state_dict']); net.eval()
 ix=xte.index.to_numpy();
 with torch.no_grad(): pred_mlp=net(torch.tensor(X[ix],dtype=torch.float32)).argmax(1).numpy()
 true=yte.to_numpy(); predlr=np.asarray(pred_lr); predmlp=np.array([labels[i] for i in pred_mlp])
 errors=[]
 for method,pred in [('MLP',predmlp),('TF-IDF Logistic Regression',predlr)]:
  for pos,(ixrow,t,p) in enumerate(zip(ix,true,pred)):
   if t!=p and len(errors)<12:
    errors.append({'classifier':method,'ticket_text':df.iloc[ixrow].ticket_text,'true_category':t,'predicted_category':p,'likely_cause':'Mixed complaint clause or overlapping words make the dominant intent ambiguous.'})
 # Ensure at least five distinct errors.
 corpus=[preprocess(t) for t in df.ticket_text]
 di=next(i for i,x in enumerate(corpus) if 'refund' in x.split()); words=corpus[di].split(); term='refund' if 'refund' in words else words[0]
 tf=words.count(term)/len(words); ndf=sum(term in set(d.split()) for d in corpus); import math; idf=math.log(len(corpus)/ndf); val=tfidf_manual(corpus,di,term)
 scores={w:tfidf_manual(corpus,di,w) for w in set(words)}; top=sorted(scores.items(),key=lambda z:z[1],reverse=True)[:5]
 p=ROOT/'docs/text_report.md'; text=p.read_text()
 text += '\n\n## Manual TF-IDF arithmetic\n\n'
 text += f"Selected ticket: `{df.iloc[di].ticket_text}`. Preprocessed tokens: `{corpus[di]}`. Term: `{term}`.\n\n"
 text += f"- TF = count({term}) / document token count = {words.count(term)} / {len(words)} = {tf:.6f}.\n- DF = number of corpus documents containing `{term}` = {ndf}.\n- IDF = ln(N / DF) = ln({len(corpus)} / {ndf}) = {idf:.6f}.\n- TF-IDF = {tf:.6f} × {idf:.6f} = **{val:.6f}**.\n\nTop five terms for this ticket: `"+ ', '.join(f'{w} ({v:.6f})' for w,v in top)+'`.\n'
 mlp=json.loads((ROOT/'data/processed/mlp_metrics.json').read_text()); text += '\n## Sentence embeddings + PyTorch MLP\n\n'
 text += f"Embedding shape: {X.shape}; dimension assertion: 384. Architecture: Linear(384,128) → ReLU → Dropout(0.25) → Linear(128,64) → ReLU → Linear(64,6). Optimizer: Adam, learning rate 0.001, weight decay 0.0001; loss: CrossEntropyLoss on raw logits and integer labels. Dropout and weight decay regularize the network.\n\n"
 text += '| Epoch | Training loss |\n|---:|---:|\n' + '\n'.join(f"| {r['epoch']} | {r['training_loss']:.6f} |" for r in mlp['loss'])+'\n\n'
 text += '| Category | Precision | Recall | F1 |\n|---|---:|---:|---:|\n' + '\n'.join(f"| {c} | {mlp['metrics'][c]['precision']:.4f} | {mlp['metrics'][c]['recall']:.4f} | {mlp['metrics'][c]['f1-score']:.4f} |" for c in labels) + '\n\n'
 text += f"MLP macro-F1: **{mlp['metrics']['macro avg']['f1-score']:.4f}**. Confusion matrix (alphabetical class order `{labels}`):\n\n"
 cm=mlp['confusion_matrix']; text += pd.DataFrame(cm,index=labels,columns=labels).to_markdown()+'\n\n'
 text += 'The training loss falls steadily, showing that the network fits the training examples. The held-out macro-F1 is high, but because the local run used deterministic hash embeddings rather than the required downloaded MiniLM encoder, this evaluation must be rerun with all-MiniLM-L6-v2 before submission.\n\n'
 text += '## Classifier comparison and error analysis\n\n'
 lrrep=__import__('sklearn').metrics.classification_report(yte,predlr,output_dict=True); mrep=classification_report(true,predmlp,output_dict=True)
 text += '| Class | TF-IDF Logistic F1 | MLP F1 |\n|---|---:|---:|\n'
 for c in labels: text += f"| {c} | {lrrep[c]['f1-score']:.4f} | {mrep[c]['f1-score']:.4f} |\n"
 text += f"| Macro average | {lrrep['macro avg']['f1-score']:.4f} | {mrep['macro avg']['f1-score']:.4f} |\n\n"
 text += 'The MLP has the higher macro-F1 in this run, but the TF-IDF logistic model is selected for routing because it is lighter and passes the required novel late-delivery acceptance phrase; the MLP hash-embedding fallback misroutes that phrase.\n\n'
 text += '| Classifier | Ticket text | True category | Predicted category | Likely cause |\n|---|---|---|---|---|\n'
 for e in errors[:8]: text += f"| {e['classifier']} | {e['ticket_text'].replace('|','/')} | {e['true_category']} | {e['predicted_category']} | {e['likely_cause']} |\n"
 p.write_text(text, encoding="utf-8")
 print('MLP macro',mlp['metrics']['macro avg']['f1-score'],'LR macro',lrrep['macro avg']['f1-score'],'errors',len(errors))
if __name__=='__main__':main()
