import re
from .embeddings import encode
from .rag import cosine_sim
MAX_CONTEXT_TOKENS=150

class Memory:
    def __init__(self): self.buffer=[]; self.key_facts={}; self.vectors=[]
    def add_turn(self,role,text):
        self.buffer.append({'role':role,'text':text})
        if role=='user':
            m=re.search(r"\bI am ([A-Z][a-z]+)|\bMy name is ([A-Z][a-z]+)",text,re.I)
            if m: self.key_facts['name']=next(x for x in m.groups() if x)
            c=re.search(r'\bfrom ([A-Z][A-Za-z -]+)',text)
            if c: self.key_facts['city']=c.group(1).strip().rstrip('.')
            o=re.search(r'\bORD\d{6}\b',text,re.I)
            if o: self.key_facts['last_order_id']=o.group(0).upper()
            self.vectors.append({'turn':len(self.vectors)+1,'text':text,'vector':encode([text])[0]})
    def history_for_prompt(self):
        chosen=[]; total=0; dropped=False
        for turn in reversed(self.buffer):
            n=len((turn['role']+' '+turn['text']).split())
            if total+n>MAX_CONTEXT_TOKENS: dropped=True; break
            chosen.append(turn); total+=n
        return list(reversed(chosen)),total,dropped
    def recall(self,query,k=2):
        if not self.vectors: return []
        q=encode([query])[0]
        rows=[{**x,'score':cosine_sim(q,x['vector'])} for x in self.vectors]
        return sorted(rows,key=lambda x:x['score'],reverse=True)[:k]
