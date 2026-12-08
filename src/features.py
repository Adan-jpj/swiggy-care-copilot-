import pandas as pd


def build_features(df):
    x=df.copy()
    dt=pd.to_datetime(x['order_date'])
    x['order_month']=dt.dt.month
    x['order_dayofweek']=dt.dt.dayofweek
    x['is_weekend']=dt.dt.dayofweek.ge(5)
    x['delay_min']=x['actual_delivery_min']-x['promised_eta_min']
    x['delay_ratio']=x['delay_min']/x['promised_eta_min'].replace(0,1)
    x['value_per_item']=x['order_value_inr']/x['items_count'].replace(0,1)
    # Explicit edges span all generated distances, including endpoints.
    x['distance_band']=pd.cut(x['delivery_distance_km'], bins=[0,3,6,9,15], labels=['Short','Medium','Long','Very_long'], include_lowest=True)
    x['membership_level_code']=x['membership_level'].map({'Basic':0,'Silver':1,'Gold':2}).astype(int)
    nominal=['city_tier','cuisine_category','payment_mode','weather']
    x=pd.get_dummies(x,columns=nominal,dtype=int)
    keep=['customer_id','order_id','refund_requested']
    return x.drop(columns=['order_date'],errors='ignore')
