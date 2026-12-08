import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from app import app
from src.data import clean_orders
from src.features import build_features
from src.text import clean_text,classify_ticket
from src.tools import get_order_details,check_delay_compensation
from src.agent import run_agent
from src.memory import Memory
from src.predict import load_model,predict_one,predict_batch
from src.rag import section_chunks,cosine_sim

ROOT=Path(__file__).resolve().parents[1]
class AcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders=pd.read_csv(ROOT/'data/raw/orders.csv')
        cls.clean=clean_orders(cls.orders)
    def test_clean_orders(self):
        self.assertEqual(len(self.clean),4000)
        self.assertEqual(int(self.clean.isna().sum().sum()),0)
        self.assertTrue(self.clean.order_id.is_unique)
    def test_features(self):
        f=build_features(self.clean)
        for c in ['order_month','order_dayofweek','is_weekend','delay_min','delay_ratio','value_per_item','distance_band','membership_level_code','order_id','customer_id','refund_requested']:
            self.assertIn(c,f.columns)
        self.assertEqual(int(f.distance_band.isna().sum()),0)
    def test_text_cleaning_and_routing(self):
        s=clean_text('ORDER #ORD000123 https://x.test @help #urgent Hello!!! 123')
        self.assertNotIn('ord000123',s); self.assertNotIn('https',s); self.assertNotIn('@',s); self.assertNotIn('#',s)
        self.assertEqual(classify_ticket('my order has not arrived and it is late')[0],'late_delivery')
    def test_policy_sections(self):
        text=(ROOT/'data/raw/policies.md').read_text()
        self.assertEqual(len(section_chunks(text)),12)
    def test_compensation_boundaries(self):
        self.assertEqual(check_delay_compensation('ORD000266')['amount_inr'],100)
        self.assertEqual(check_delay_compensation('ORD000047')['amount_inr'],50)
        self.assertEqual(check_delay_compensation('ORD000009')['amount_inr'],50)
        self.assertEqual(check_delay_compensation('ORD000001')['amount_inr'],0)
    def test_agent_validation(self):
        self.assertEqual(len(run_agent('Where is ORD00026?',Memory())['trace']),0)
        self.assertEqual([x['action'] for x in run_agent('ORD999999 never reached me',Memory())['trace']],['get_order_details'])
    def test_model_versions_and_batch_agreement(self):
        load_model('v1'); load_model('v2')
        sample=self.clean.head(20)
        batch=predict_batch(ROOT/'data/processed/orders_clean.csv',ROOT/'data/processed/test_predictions.csv')
        for i,(_,row) in enumerate(sample.iterrows()):
            p=predict_one(row.drop(labels=['refund_requested']).to_dict())['risk_probability']
            self.assertLessEqual(abs(p-float(batch.iloc[i].risk_probability)),1e-9)
    def test_api(self):
        c=TestClient(app)
        self.assertEqual(c.get('/health').status_code,200)
        self.assertEqual(c.post('/triage',json={}).status_code,422)
        self.assertEqual(c.post('/ask',json={}).status_code,422)
        self.assertEqual(c.post('/predict-risk',json={}).status_code,422)
if __name__=='__main__': unittest.main()
