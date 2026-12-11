
import unittest
import pandas as pd

from src.data import audit_orders

class DataAuditTests(unittest.TestCase):

    def test_clean_dataset_passes(self):
        df = pd.DataFrame({
            'order_id': ['ORD001', 'ORD002'],
            'order_date': ['01-12-2026', '02-12-2026'],
            'restaurant_rating': [4.5, 3.8],
            'customer_age': [22, 25],
            'order_value_inr': [250, 400]
        })

        result = audit_orders(df)

        self.assertEqual(
            result['quality_summary']['status'],
            'PASS'
        )

    def test_duplicate_order_ids_detected(self):
        df = pd.DataFrame({
            'order_id': ['ORD001', 'ORD001'],
            'order_date': ['01-12-2026', '02-12-2026'],
            'restaurant_rating': [4.5, 3.8],
            'customer_age': [22, 25],
            'order_value_inr': [250, 400]
        })

        result = audit_orders(df)

        self.assertEqual(
            result['quality_summary']['duplicate_order_ids'],
            1
        )

    def test_invalid_dates_detected(self):
        df = pd.DataFrame({
            'order_id': ['ORD001'],
            'order_date': ['invalid-date'],
            'restaurant_rating': [4.5],
            'customer_age': [22],
            'order_value_inr': [250]
        })

        result = audit_orders(df)

        self.assertEqual(
            result['quality_summary']['invalid_order_dates'],
            1
        )

    def test_invalid_numeric_values_detected(self):
        df = pd.DataFrame({
            'order_id': ['ORD001'],
            'order_date': ['01-12-2026'],
            'restaurant_rating': ['unknown'],
            'customer_age': [22],
            'order_value_inr': [250]
        })

        result = audit_orders(df)

        self.assertEqual(
            result['quality_summary']['invalid_numeric_values'][
                'restaurant_rating'
            ],
            1
        )

    def test_out_of_range_values_detected(self):
        df = pd.DataFrame({
            'order_id': ['ORD001'],
            'order_date': ['01-12-2026'],
            'restaurant_rating': [8],
            'customer_age': [150],
            'order_value_inr': [-100]
        })

        result = audit_orders(df)

        violations = result['quality_summary']['domain_violations']

        self.assertEqual(
            violations['restaurant_rating_out_of_range'], 1
        )
        self.assertEqual(
            violations['customer_age_out_of_range'], 1
        )
        self.assertEqual(
            violations['negative_order_values'], 1
        )

if __name__ == '__main__':
    unittest.main()