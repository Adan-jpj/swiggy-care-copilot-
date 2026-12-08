from pathlib import Path
import joblib, pandas as pd
from .features import build_features

ROOT=Path(__file__).resolve().parents[1]
RISK_THRESHOLD=0.20

def load_model(version='v2'):
    if version not in ('v1','v2'): raise ValueError('version must be v1 or v2')
    return joblib.load(ROOT/'models'/f'model_{version}.pkl')

def _prepare(order_dict):
    row=pd.DataFrame([order_dict])
    feat=build_features(row)
    seg=pd.read_csv(ROOT/'data/processed/customer_segments.csv')
    feat=feat.merge(seg,on='customer_id',how='left')
    feat['segment']=feat['segment'].fillna(-1).astype(str)
    return feat

def predict_one(order_dict):
    artifact=load_model('v2'); model=artifact['pipeline']; x=_prepare(order_dict)
    x=x.reindex(columns=artifact['features'],fill_value=0)
    p=float(model.predict_proba(x)[0,1])
    return {'risk_probability':p,'threshold':RISK_THRESHOLD,'flag':bool(p>=RISK_THRESHOLD)}

def predict_batch(input_csv,output_csv):
    df=pd.read_csv(input_csv); seg=pd.read_csv(ROOT/'data/processed/customer_segments.csv')
    x=build_features(df).merge(seg,on='customer_id',how='left'); x['segment']=x.segment.fillna(-1).astype(str)
    artifact=load_model('v2'); model=artifact['pipeline']; x=x.reindex(columns=artifact['features'],fill_value=0); probs=model.predict_proba(x)[:,1]
    out=df[['order_id']].copy(); out['risk_probability']=probs; out['flag']=probs>=RISK_THRESHOLD
    out.to_csv(output_csv,index=False)
    return out
