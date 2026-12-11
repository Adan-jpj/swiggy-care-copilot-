
import unittest
import pandas as pd

from src.features import (
    build_features,
    validate_feature_input
)


def sample_orders():
    return pd.DataFrame({
        'order_id': [1, 2],
        'customer_id': [101, 102],
        'order_date': ['01-12-2026', '02-12-2026'],
        'actual_delivery_min': [42, 35],
        'promised_eta_min': [35, 30],
        'order_value_inr': [450, 300],
        'items_count': [3, 2],
        'delivery_distance_km': [2.5, 5.0],
        'membership_level': ['Gold', 'Silver'],
        'city_tier': ['Metro', 'Tier-2'],
        'cuisine_category': ['Indian', 'Chinese'],
        'payment_mode': ['UPI', 'Card'],
        'weather': ['Clear', 'Rain'],
        'refund_requested': [0, 1]
    })


class TestFeatureValidation(unittest.TestCase):

    def test_valid_input_passes(self):
        df = sample_orders()
        self.assertTrue(validate_feature_input(df))

    def test_missing_required_column_fails(self):
        df = sample_orders().drop(columns=['items_count'])

        with self.assertRaisesRegex(ValueError, 'missing required columns'):
            build_features(df)

    def test_invalid_membership_level_fails(self):
        df = sample_orders()
        df.loc[0, 'membership_level'] = 'Platinum'

        with self.assertRaisesRegex(ValueError, 'Unknown membership'):
            build_features(df)

    def test_invalid_date_fails(self):
        df = sample_orders()
        df.loc[0, 'order_date'] = 'not-a-date'

        with self.assertRaisesRegex(ValueError, 'invalid order dates'):
            build_features(df)

    def test_invalid_numeric_value_fails(self):
        df = sample_orders()
        df.loc[0, 'items_count'] = 'invalid'

        with self.assertRaisesRegex(ValueError, 'invalid numeric values'):
            build_features(df)

    def test_zero_eta_fails(self):
        df = sample_orders()
        df.loc[0, 'promised_eta_min'] = 0

        with self.assertRaisesRegex(ValueError, 'ETA must be greater'):
            build_features(df)

    def test_zero_items_fails(self):
        df = sample_orders()
        df.loc[0, 'items_count'] = 0

        with self.assertRaisesRegex(ValueError, 'Items count must be greater'):
            build_features(df)

    def test_out_of_range_distance_fails(self):
        df = sample_orders()
        df.loc[0, 'delivery_distance_km'] = 16

        with self.assertRaisesRegex(ValueError, 'Delivery distance'):
            build_features(df)

    def test_existing_feature_columns_are_preserved(self):
        df = sample_orders()
        result = build_features(df)

        self.assertIn('order_month', result.columns)
        self.assertIn('delay_min', result.columns)
        self.assertIn('delay_ratio', result.columns)
        self.assertIn('value_per_item', result.columns)
        self.assertIn('distance_band', result.columns)
        self.assertIn('membership_level_code', result.columns)

        self.assertNotIn('order_date', result.columns)

    def test_original_input_is_not_modified(self):
        df = sample_orders()
        original = df.copy(deep=True)

        build_features(df)

        pd.testing.assert_frame_equal(df, original)


if __name__ == '__main__':
    unittest.main()
