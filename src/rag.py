from pathlib import Path
import re, json, numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from .embeddings import encode
ROOT=Path(__file__).resolve().parents[1]

def section_chunks(text):
    parts=re.split(r'(?=^## P\d{2})',text,flags=re.M)
    return [{'chunk_id':re.search(r'P\d{2}',p).group(0),'text':p.strip()} for p in parts if re.search(r'P\d{2}',p)]

def fixed_chunks(text,size=200):
    return [{'chunk_id':f'F{i:03d}','text':text[i:i+size]} for i in range(0,len(text),size)]

def cosine_sim(a,b):
    a=np.asarray(a); b=np.asarray(b); den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den else 0.0

def build_store(chunks,path=None):
    vec=encode([c['text'] for c in chunks])
    assert vec.shape[1]==384
    store=[{**c,'vector':v.tolist()} for c,v in zip(chunks,vec)]
    if path: Path(path).write_text(json.dumps(store),encoding='utf-8')
    return store

def retrieve(query,k=3,store=None):
    if store is None:
        p=ROOT/'data/processed/policy_store.json'; store=json.loads(p.read_text())
    q=encode([query])[0]
    scored=[{**c,'score':cosine_sim(q,np.array(c['vector']))} for c in store]
    return sorted(scored,key=lambda z:z['score'],reverse=True)[:k]
