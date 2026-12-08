"""Train required ticket MLP using MiniLM embeddings when available."""
from pathlib import Path
import json, numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report,confusion_matrix
from .embeddings import encode
from .data import read_tickets
ROOT=Path(__file__).resolve().parents[1]

def run():
    torch.manual_seed(42); np.random.seed(42)
    df=read_tickets(ROOT/'data/raw/tickets.csv'); X=encode(df.ticket_text.tolist()); assert X.shape[1]==384
    le=LabelEncoder(); y=le.fit_transform(df.category)
    ix_train,ix_test=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
    tx=torch.tensor(X[ix_train],dtype=torch.float32); ty=torch.tensor(y[ix_train],dtype=torch.long)
    vx=torch.tensor(X[ix_test],dtype=torch.float32); vy=torch.tensor(y[ix_test],dtype=torch.long)
    net=nn.Sequential(nn.Linear(384,128),nn.ReLU(),nn.Dropout(.25),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,len(le.classes_)))
    opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss(); rows=[]
    for epoch in range(1,101):
        net.train(); opt.zero_grad(); logits=net(tx); loss=loss_fn(logits,ty); loss.backward(); opt.step()
        if epoch%10==0: rows.append({'epoch':epoch,'training_loss':float(loss.item())})
    net.eval()
    with torch.no_grad(): pred=net(vx).argmax(1).numpy()
    torch.save({'state_dict':net.state_dict(),'classes':le.classes_.tolist()},ROOT/'models/ticket_mlp_v1.pt')
    report=classification_report(y[ix_test],pred,target_names=le.classes_,output_dict=True)
    out={'loss':rows,'metrics':report,'confusion_matrix':confusion_matrix(y[ix_test],pred).tolist(),'embedding_backend':'all-MiniLM-L6-v2 if available; deterministic hash fallback otherwise'}
    (ROOT/'data/processed/mlp_metrics.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':run()
