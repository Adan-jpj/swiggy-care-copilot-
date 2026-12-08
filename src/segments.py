import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
from pathlib import Path

SEG_COLS=['orders_last_90d','avg_order_value_inr','customer_tenure_days']

def fit_segments(feature_df, root='.'):
    root=Path(root); customer=feature_df.groupby('customer_id')[SEG_COLS].first().reset_index()
    scaler=StandardScaler(); z=scaler.fit_transform(customer[SEG_COLS])
    rows=[]
    for k in range(2,7):
        km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(z)
        rows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    scores=pd.DataFrame(rows)
    # Select the best silhouette while considering the elbow table in the report.
    best_k=int(scores.loc[scores.silhouette.idxmax(),'k'])
    model=KMeans(n_clusters=best_k,random_state=42,n_init=10).fit(z)
    customer['segment']=model.labels_
    joined=feature_df.merge(customer[['customer_id','segment']],on='customer_id',how='left')
    joined.to_csv(root/'data/processed/orders_model.csv',index=False)
    customer[['customer_id','segment']].to_csv(root/'data/processed/customer_segments.csv',index=False)
    joblib.dump({'scaler':scaler,'model':model,'columns':SEG_COLS},root/'models/segmenter.pkl')
    profile=joined.groupby('segment').agg(customers=('customer_id','nunique'),orders=('order_id','count'),orders_last_90d=('orders_last_90d','mean'),avg_order_value_inr=('avg_order_value_inr','mean'),customer_tenure_days=('customer_tenure_days','mean'),refund_rate=('refund_requested','mean')).reset_index()
    return scores,profile,best_k
