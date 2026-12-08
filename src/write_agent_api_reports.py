from pathlib import Path
import json,time
import pandas as pd
from fastapi.testclient import TestClient
from src.agent import run_agent
from src.memory import Memory
from app import app
ROOT=Path(__file__).resolve().parents[1]; DOC=ROOT/'docs'
def main():
 turns=['Hi, I am Aarav from Pune.','My order ORD000266 was very late.','Will I get any compensation for it?','Also what is the refund timeline for UPI?','Can I use two promo codes next time?','How do I change my registered mobile number?','Do Gold members get free delivery?','The app freezes on the cart page.','What is the cancellation fee after the restaurant accepts?','Is Cash on Delivery allowed for a 2500 rupee order?','Remind me which order I complained about and what is my name?','What did I ask earlier about changing my number?']
 s=Memory(); lines=['# Agent report','','## Rule table','','| Condition | Tool action |','|---|---|','| Empty message | Refuse; no tools |','| Malformed order ID | Refuse; no tools |','| Well-formed unknown ID | Call `get_order_details` once, then refuse |','| Any valid order ID | Get details and delay compensation; also risk prediction when explicitly present in current message |','| Lateness/compensation without ID | Reuse remembered order ID, then get details and compensation |','| Policy question | `search_policy` |','| Memory question | Put key facts or recalled user turn first with `[MEMORY]` source tag |','']
 lines += ['## Twelve-turn scripted session','']
 for i,msg in enumerate(turns,1):
  recall=s.recall(msg,2)
  result=run_agent(msg,s); hist,tokens,dropped=s.history_for_prompt()
  lines += [f'### Turn {i}',f'- User: {msg}',f'- Assistant: {result["answer"]}',f'- Tools called: {", ".join(x["action"] for x in result["trace"]) or "none"}',f'- Buffer tokens: {tokens}',f'- Older turns dropped from buffer view: {dropped}',f'- Recalled turns before current user turn: '+('; '.join(f"turn {x['turn']} (cosine={x['score']:.4f}): {x['text']}" for x in recall) if recall else 'none'),'']
 lines += ['## Validation behaviour','','| Input | Tool calls | Result |','|---|---|---|']
 for msg in ['', 'Where is ORD00026?', 'ORD999999 never reached me']:
  result=run_agent(msg,Memory()); tools=', '.join(x['action'] for x in result['trace']) or 'none'; lines.append(f'| `{msg}` | {tools} | {result["answer"]} |')
 lines += ['','## Eight scenario checks','','| # | Message | Tools | Actual delay | Actual INR | Expected | Match |','|---:|---|---|---:|---:|---|---|']
 scenarios=[('ORD000266 was delivered so late, what do I get?',104,100,'P01'),('Order ORD000047 arrived late',58,50,'P01'),('ORD000009 reached after a long wait',30,50,'P01'),('ORD000001 was a bit late',29,0,'P01'),('ORD000002 was fine, just checking the status',8,0,'P01'),('ORD999999 never reached me',None,None,'not found'),('Where is ORD00026?',None,None,'malformed'),('How long does a card refund take?',None,None,'P02')]
 for i,(msg,ed,ea,expected) in enumerate(scenarios,1):
  res=run_agent(msg,Memory()); obs=[x['observation'] for x in res['trace']]; comp=next((x for x in obs if isinstance(x,dict) and 'amount_inr' in x),None); detail=next((x for x in obs if isinstance(x,dict) and 'delay_min' in x and 'amount_inr' not in x),None)
  tools=', '.join(x['action'] for x in res['trace']) or 'none'; ad=comp['delay_min'] if comp else detail.get('delay_min') if detail else None; aa=comp['amount_inr'] if comp else None
  match=(ad==ed and aa==ea) if ed is not None else (('error' in obs[0]) if expected=='not found' and obs else (not res['trace'] if expected=='malformed' else '[P02]' in res['answer']))
  lines.append(f'| {i} | {msg} | {tools} | {ad} | {aa} | {expected} | {match} |')
 lines += ['','','## Single agent or several','','- One agent is appropriate because all actions share one order record, one customer conversation, and one policy handbook.','- It keeps validation, routing, tool selection and memory in one transparent control loop.','- Splitting is useful when domains are independently owned or require different permissions.','- It is also useful when independent tasks can run concurrently at high volume.','- A future triage agent would classify ticket text and pass the category onward.','- An order-risk agent would validate order IDs and return order facts plus risk probability.','- A policy-answer agent would retrieve and cite handbook sections; the orchestrator would pass customer facts and tool observations between agents.']
 (DOC/'agent_report.md').write_text('\n'.join(lines))
 # API log via actual FastAPI test client requests
 client=TestClient(app); api=['# API request log','','Start command: `uvicorn app:app --host 127.0.0.1 --port 8000`','','Requests below were executed against the FastAPI application with the same ASGI routes using TestClient; times are local request durations in milliseconds.']
 # use real cleaned order
 row=pd.read_csv(ROOT/'data/processed/orders_clean.csv').iloc[0].drop(labels=['refund_requested']).to_dict()
 row['order_date']=str(row['order_date'])
 payload={k:(v.item() if hasattr(v,'item') else v) for k,v in row.items()}
 tests=[('predict-risk',{'POST':'/predict-risk'},[payload,{},payload]),('triage',{'POST':'/triage'},[{'text':'my order is late'}, {}, {'text':'money got debited but order not confirmed'}]),('ask',{'POST':'/ask'},[{'message':'How long does a card refund take?','session_id':'api-demo'}, {}, {'message':'ORD999999 never reached me','session_id':'api-demo2'}])]
 for name,_,bodies in tests:
  api += [f'## POST /{name}','']
  for j,body in enumerate(bodies,1):
   t=time.perf_counter(); resp=client.post('/'+name,json=body); ms=(time.perf_counter()-t)*1000
   api += [f'### Request {j}', 'Request JSON:', '```json',json.dumps(body,indent=2,default=str),'```','Response JSON:', '```json',json.dumps(resp.json(),indent=2,default=str),'```',f'Response time: {ms:.3f} ms','']
 # batch and realtime benchmark
 from src.predict import predict_one,predict_batch
 sample=pd.read_csv(ROOT/'data/processed/orders_clean.csv').head(100)
 times=[]
 for _,r in sample.iterrows():
  d=r.drop(labels=['refund_requested']).to_dict(); t=time.perf_counter(); predict_one(d); times.append((time.perf_counter()-t)*1000)
 t=time.perf_counter(); batch=predict_batch(ROOT/'data/processed/orders_clean.csv',ROOT/'data/processed/batch_predictions.csv'); batch_ms=(time.perf_counter()-t)*1000
 api += ['## Batch versus real-time prediction','','| Mode | Total time | Per-order time |','|---|---:|---:|',f'| 100 real-time `predict_one` calls (average) | {sum(times):.3f} ms | {sum(times)/len(times):.3f} ms |',f'| Batch prediction over 4,000 orders | {batch_ms:.3f} ms | {batch_ms/4000:.3f} ms |','','Use batch mode for scheduled proactive review lists across thousands of orders; vectorized batch processing reduces repeated setup overhead. Use real-time prediction for a single incoming order during a care conversation, where immediate response matters more than throughput.']
 (DOC/'api_log.md').write_text('\n'.join(api))
if __name__=='__main__':main()
