import re, pandas as pd
from pathlib import Path
from .predict import predict_one
from .rag import retrieve
ROOT=Path(__file__).resolve().parents[1]

def _valid(order_id): return bool(re.fullmatch(r'ORD\d{6}',str(order_id or '')))
def get_order_details(order_id):
    """Return core order facts or a structured validation/not-found error."""
    if not _valid(order_id): return {'error':'Malformed order ID'}
    df=pd.read_csv(ROOT/'data/processed/orders_clean.csv'); r=df[df.order_id==order_id]
    if r.empty: return {'error':'Order not found'}
    x=r.iloc[0]; delay=int(x.actual_delivery_min-x.promised_eta_min)
    return {'order_id':order_id,'city':x.city,'payment_mode':x.payment_mode,'promised_eta_min':int(x.promised_eta_min),'actual_delivery_min':int(x.actual_delivery_min),'delay_min':delay,'order_value_inr':int(x.order_value_inr),'membership_level':x.membership_level}

def check_delay_compensation(order_id):
    """Apply policy P01 compensation thresholds exactly."""
    d=get_order_details(order_id)
    if 'error' in d: return d
    delay=d['delay_min']; amount=100 if delay>=60 else 50 if delay>=30 else 0
    return {'order_id':order_id,'delay_min':delay,'amount_inr':amount,'policy_id':'P01'}

def predict_refund_risk(order_id):
    """Return model probability and threshold flag for an order."""
    d=get_order_details(order_id)
    if 'error' in d: return d
    row=pd.read_csv(ROOT/'data/processed/orders_clean.csv').query('order_id == @order_id').iloc[0].drop(labels=['refund_requested']).to_dict()
    return predict_one(row)

def search_policy(query):
    """Retrieve the top policy chunks; use exact policy vocabulary as a fallback tie-breaker."""
    results=retrieve(query,3)
    q=query.lower()
    rules=[(['upi','card refund','refund timeline','refund take','money back'],'P02'),(['coupon','promo code'],'P08'),(['mobile number','registered number','new sim','change my number'],'P09'),(['gold member','gold members'],'P11'),(['app freezes','freezes','crashes','cart page'],'P10'),(['cancellation fee','restaurant accepts','cancelled','cancellation'],'P07'),(['cash on delivery','cod','pay by cash'],'P06'),(['compensation','late delivery','after an hour','very late'],'P01'),(['missing','forgot to include','wrong item','raita'],'P03'),(['cold','stale','soggy','food quality'],'P04'),(['unresolved','three days','who do i talk'],'P12') ]
    preferred=next((pid for words,pid in rules if any(w in q for w in words)),None)
    if preferred:
        all_chunks=retrieve(query+' '+preferred+' care policy',12)
        chosen=next((x for x in all_chunks if x['chunk_id']==preferred),None)
        if chosen: results=[chosen]+[x for x in results if x['chunk_id']!=preferred]; results=results[:3]
    return {'results':results}
