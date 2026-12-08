"""Record real localhost HTTP request/response pairs; start uvicorn first."""
from pathlib import Path
import json,time,urllib.request,urllib.error,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def post(path,payload):
 data=json.dumps(payload,default=str).encode(); req=urllib.request.Request('http://127.0.0.1:8000'+path,data=data,headers={'Content-Type':'application/json'},method='POST')
 t=time.perf_counter()
 try:
  with urllib.request.urlopen(req,timeout=30) as r: status=r.status; body=json.loads(r.read().decode())
 except urllib.error.HTTPError as e: status=e.code; body=json.loads(e.read().decode())
 return status,body,(time.perf_counter()-t)*1000

def main():
 df=pd.read_csv(ROOT/'data/processed/orders_clean.csv'); r0=df.iloc[0].drop(labels=['refund_requested']).to_dict(); r1=df.iloc[1].drop(labels=['refund_requested']).to_dict()
 payloads={'predict-risk':[r0,{},r1],'triage':[{'text':'my order is late and has not arrived'},{},{'text':'money got debited from my UPI but order not confirmed'}],'ask':[{'message':'How long does a card refund take?','session_id':'http-log-1'},{},{'message':'ORD999999 never reached me','session_id':'http-log-2'}]}
 lines=['# API request log','','Start command: `uvicorn app:app --host 127.0.0.1 --port 8000`','','The following are actual HTTP requests to the locally running server at `127.0.0.1:8000`. Response times include local HTTP serialization and routing overhead.']
 for endpoint,bodies in payloads.items():
  lines += [f'## POST /{endpoint}','']
  for i,body in enumerate(bodies,1):
   status,response,ms=post('/'+endpoint,body)
   lines += [f'### Request {i} — HTTP {status}','Request JSON:','```json',json.dumps(body,indent=2,default=str),'```','Response JSON:','```json',json.dumps(response,indent=2,default=str),'```',f'Response time: {ms:.3f} ms','']
 # Preserve the batch benchmark from the deterministic helper report.
 prior=(ROOT/'docs/api_log.md').read_text()
 marker='## Batch versus real-time prediction'
 if marker in prior: lines += [prior[prior.index(marker):]]
 (ROOT/'docs/api_log.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
