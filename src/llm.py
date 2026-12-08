import re

def build_prompt(query,chunks,history=None,insufficient=False):
    context='\n\n'.join(f"[{c.get('chunk_id','MEMORY')}] {c.get('text','')}" for c in chunks)
    if insufficient: context='[INSUFFICIENT] No applicable policy context retrieved.'
    return f'''Goal\nAnswer the customer question using only supplied context. Question: {query}\n\nContext\n{context}\n\nConstraint\nUse only context, cite its source tag, say plainly if context is insufficient, under 80 words.\n\nFormat\nAnswer: <concise answer> [SOURCE]\n\nExample\nQ: How long does UPI refund take?\nA: UPI refunds take 2 to 3 business days after approval. [P02]\nQ: What is Australia's capital?\nA: No policy found for this question.\n\nHistory\n{history or ''}'''

def mock_llm(prompt):
    if '[INSUFFICIENT]' in prompt: return 'No policy found for this question.'
    m=re.search(r'^\[(P\d{2}|MEMORY)\]\s*(.*?)(?=\n\n|$)',prompt,re.M|re.S)
    if not m: return 'No policy found for this question.'
    tag,text=m.group(1),m.group(2).strip().replace('\n',' ')
    return (text[:400] + f' [{tag}]')

MIN_SCORE=.17

def answer(query,min_score=MIN_SCORE):
    from .rag import retrieve
    hits=retrieve(query,3)
    sufficient=bool(hits and hits[0]['score']>=min_score)
    return mock_llm(build_prompt(query,hits[:1] if sufficient else [],insufficient=not sufficient))
