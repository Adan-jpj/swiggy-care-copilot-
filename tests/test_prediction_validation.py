
import unittest
import pandas as pd

from src.predict import (
    validate_prediction_input,
    predict_one,
    predict_batch
)


def sample_order():
    return {
        'order_id': 'ORD_TEST_001',
        'customer_id': 'C0001',
        'order_date': '16-03-2026',
        'order_hour': 22,
        'city': 'Mumbai',
        'city_tier': 'Metro',
        'cuisine_category': 'Biryani',
        'membership_level': 'Silver',
        'payment_mode': 'UPI',
        'weather': 'Clear',
        'items_count': 4,
        'order_value_inr': 864,
        'delivery_distance_km': 3.0,
        'promised_eta_min': 33,
        'actual_delivery_min': 57,
        'restaurant_rating': 3.4,
        'customer_age': 29.0,
        'customer_tenure_days': 654,
        'orders_last_90d': 4,
        'avg_order_value_inr': 766
    }


class TestPredictionValidation(unittest.TestCase):

    def test_valid_order_passes(self):
        df = pd.DataFrame([sample_order()])
        self.assertTrue(validate_prediction_input(df))

    def test_empty_input_fails(self):
        with self.assertRaisesRegex(ValueError, 'empty'):
            validate_prediction_input(pd.DataFrame())

    def test_missing_column_fails(self):
        df = pd.DataFrame([sample_order()])
        df = df.drop(columns=['customer_id'])

        with self.assertRaisesRegex(ValueError, 'missing required columns'):
            validate_prediction_input(df)

    def test_missing_order_id_fails(self):
        order = sample_order()
        order['order_id'] = None

        with self.assertRaisesRegex(ValueError, 'missing order_id'):
            validate_prediction_input(pd.DataFrame([order]))

    def test_empty_customer_id_fails(self):
        order = sample_order()
        order['customer_id'] = ' '

        with self.assertRaisesRegex(ValueError, 'empty customer_id'):
            validate_prediction_input(pd.DataFrame([order]))

    def test_duplicate_order_ids_fail(self):
        order = sample_order()
        df = pd.DataFrame([order, order])

        with self.assertRaisesRegex(ValueError, 'duplicate order IDs'):
            validate_prediction_input(df)

    def test_invalid_dictionary_fails(self):
        with self.assertRaisesRegex(TypeError, 'dictionary'):
            predict_one(['invalid'])

    def test_single_prediction_returns_expected_keys(self):
        result = predict_one(sample_order())

        self.assertIn('risk_probability', result)
        self.assertIn('threshold', result)
        self.assertIn('flag', result)

        self.assertGreaterEqual(result['risk_probability'], 0)
        self.assertLessEqual(result['risk_probability'], 1)

    def test_batch_prediction_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            predict_batch(
                'data/processed/nonexistent_test_file.csv',
                'data/processed/test_output.csv'
            )


if __name__ == '__main__':
    unittest.main()
