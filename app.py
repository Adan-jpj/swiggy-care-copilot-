from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from typing import Optional
from src.predict import predict_one,RISK_THRESHOLD
from src.text import classify_ticket
from src.agent import run_agent
from src.memory import Memory
app=FastAPI(title='Swiggy Care Copilot',version='1.0.0')
sessions={}
class OrderInput(BaseModel):
    customer_id:str; order_id:str; order_date:str; order_hour:int; city:str; city_tier:str; cuisine_category:str; membership_level:str; payment_mode:str; weather:str; items_count:int; order_value_inr:float; delivery_distance_km:float; promised_eta_min:int; actual_delivery_min:int; restaurant_rating:float; customer_age:float; customer_tenure_days:int; orders_last_90d:int; avg_order_value_inr:float; is_high_value_order:Optional[bool]=False
class TicketInput(BaseModel): text:str=Field(min_length=1)
class AskInput(BaseModel): message:str=Field(min_length=1); session_id:str=Field(min_length=1)
@app.get('/health')
def health(): return {'status':'ok','model_version':'v2'}
@app.post('/predict-risk')
def predict_risk(payload:OrderInput):
    try: return {**predict_one(payload.model_dump()),'risk_threshold':RISK_THRESHOLD}
    except Exception as e: raise HTTPException(status_code=422,detail=str(e))
@app.post('/triage')
def triage(payload:TicketInput):
    try:
        c,p=classify_ticket(payload.text); return {'category':c,'confidence':p}
    except Exception as e: raise HTTPException(status_code=503,detail=str(e))
@app.post('/ask')
def ask(payload:AskInput):
    session=sessions.setdefault(payload.session_id,Memory())
    try: return run_agent(payload.message,session)
    except Exception as e: raise HTTPException(status_code=422,detail=str(e))
