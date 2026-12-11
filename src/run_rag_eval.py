from pathlib import Path
import json, re, numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from .rag import section_chunks,fixed_chunks,build_store,retrieve,cosine_sim
from .embeddings import encode, get_embedding_backend
ROOT=Path(__file__).resolve().parents[1]
QUESTIONS=[('My food reached after an hour, do I get anything for the wait?','P01'),('How long until the money is back in my bank account after cancelling?','P02'),('They forgot to include my raita','P03'),('The biryani was stone cold and soggy when it arrived','P04'),('Amount debited from my UPI but the order did not go through','P05'),('Can I pay by cash for a 3000 rupee order?','P06'),('I changed my mind right after placing the order, any charge?','P07'),('Can I use two coupons together?','P08'),('I got a new SIM and need to update my registered number','P09'),('The app freezes whenever I open the cart','P10'),('Do Gold members pay delivery fee on small orders?','P11'),('Nobody solved my issue for three days, who do I talk to?','P12')]
def keyword(q,chunks):
    words=[w for w in re.findall(r'\w+',q.lower()) if w not in ENGLISH_STOP_WORDS]
    scored=[]
    for c in chunks:
        t=set(re.findall(r'\w+',c['text'].lower())); scored.append((sum(w in t for w in words),c))
    return [c for _,c in sorted(scored,key=lambda z:z[0],reverse=True)[:3]]
def run():
    text=(ROOT/'data/raw/policies.md').read_text(); sec=section_chunks(text); fixed=fixed_chunks(text,200)
    secstore=build_store(sec,ROOT/'data/processed/policy_store.json'); fixstore=build_store(fixed)
    # cosine verification over at least 20 pairs
    vec=encode([x['text'] for x in sec[:6]]); fixed_vec=encode([x['text'] for x in fixed]); assert vec.shape[1]==384 and fixed_vec.shape[1]==384
    diffs=[abs(cosine_sim(vec[i],vec[j])-float(cosine_similarity(vec[i:i+1],vec[j:j+1])[0,0])) for i in range(6) for j in range(6)]
    rows=[]
    for q,truth in QUESTIONS:
        sem=retrieve(q,3,secstore); fix=retrieve(q,3,fixstore); kw=keyword(q,sec)
        rows.append({'question':q,'correct':truth,'section_top1':sem[0]['chunk_id'],'section_top3': [x['chunk_id'] for x in sem],'fixed_top1':fix[0]['chunk_id'],'fixed_top3':[x['chunk_id'] for x in fix],'keyword_top1':kw[0]['chunk_id'],'keyword_top3':[x['chunk_id'] for x in kw]})
    metrics={}
    for method,top1,top3 in [('section','section_top1','section_top3'),('fixed','fixed_top1','fixed_top3'),('keyword','keyword_top1','keyword_top3')]:
        def overlaps(cid,policy):
            sec_chunk=next(c for c in sec if c['chunk_id']==policy); start=text.find(sec_chunk['text']); end=start+len(sec_chunk['text']); off=int(cid[1:]); return max(start,off)<min(end,off+200)
        h1=sum(r[top1]==r['correct'] if method=='section' else (any(overlaps(r[top1],r['correct']) for _ in [0]) if method=='fixed' else r[top1]==r['correct']) for r in rows)
        h3=sum((r['correct'] in r[top3]) if method=='section' else (any(overlaps(cid,r['correct']) for cid in r[top3]) if method=='fixed' else r['correct'] in r[top3]) for r in rows)
        metrics[method]={'hit1':h1,'hit3':h3}
    out={'questions':rows,'metrics':metrics,'cosine_max_abs_diff':max(diffs),'section_chunks':len(sec),'fixed_chunks':len(fixed),'embedding_backend':get_embedding_backend(),'embedding_dimension':384}
    (ROOT/'data/processed/rag_metrics.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':run()
