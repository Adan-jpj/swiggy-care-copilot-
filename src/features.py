
import numpy as np
import pandas as pd


REQUIRED_FEATURE_COLUMNS = [
    'order_date',
    'actual_delivery_min',
    'promised_eta_min',
    'order_value_inr',
    'items_count',
    'delivery_distance_km',
    'membership_level',
    'city_tier',
    'cuisine_category',
    'payment_mode',
    'weather'
]

NUMERIC_FEATURE_COLUMNS = [
    'actual_delivery_min',
    'promised_eta_min',
    'order_value_inr',
    'items_count',
    'delivery_distance_km'
]

MEMBERSHIP_LEVELS = {
    'Basic': 0,
    'Silver': 1,
    'Gold': 2
}


def validate_feature_input(df):
    """Validate the input before creating model features."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Feature input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Feature input dataset is empty.")

    missing_columns = [
        column for column in REQUIRED_FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Feature input is missing required columns: {missing_columns}"
        )

    missing_values = [
        column for column in REQUIRED_FEATURE_COLUMNS
        if df[column].isna().any()
    ]

    if missing_values:
        raise ValueError(
            f"Feature input contains missing values in: {missing_values}"
        )

    parsed_dates = pd.to_datetime(
        df['order_date'],
        errors='coerce'
    )

    if parsed_dates.isna().any():
        raise ValueError("Feature input contains invalid order dates.")

    for column in NUMERIC_FEATURE_COLUMNS:
        converted = pd.to_numeric(df[column], errors='coerce')

        invalid = (
            converted.isna()
            | ~np.isfinite(converted)
        )

        if invalid.any():
            raise ValueError(
                f"Feature column '{column}' contains invalid numeric values."
            )

    eta = pd.to_numeric(df['promised_eta_min'])
    if (eta <= 0).any():
        raise ValueError("Promised ETA must be greater than zero.")

    items = pd.to_numeric(df['items_count'])
    if (items <= 0).any():
        raise ValueError("Items count must be greater than zero.")

    distance = pd.to_numeric(df['delivery_distance_km'])
    if ((distance <= 0) | (distance > 15)).any():
        raise ValueError(
            "Delivery distance must be greater than 0 and at most 15 km."
        )

    unknown_levels = sorted(
        set(df['membership_level'].unique()) - set(MEMBERSHIP_LEVELS)
    )

    if unknown_levels:
        raise ValueError(
            f"Unknown membership levels: {unknown_levels}"
        )

    return True


def build_features(df):
    """Create model features while preserving existing feature names."""

    validate_feature_input(df)

    x = df.copy()

    dt = pd.to_datetime(x['order_date'])
    x['order_month'] = dt.dt.month
    x['order_dayofweek'] = dt.dt.dayofweek
    x['is_weekend'] = dt.dt.dayofweek.ge(5)

    x['delay_min'] = (
        x['actual_delivery_min'] - x['promised_eta_min']
    )

    x['delay_ratio'] = (
        x['delay_min'] /
        x['promised_eta_min'].replace(0, 1)
    )

    x['value_per_item'] = (
        x['order_value_inr'] /
        x['items_count'].replace(0, 1)
    )

    x['distance_band'] = pd.cut(
        x['delivery_distance_km'],
        bins=[0, 3, 6, 9, 15],
        labels=['Short', 'Medium', 'Long', 'Very_long'],
        include_lowest=True
    )

    x['membership_level_code'] = (
        x['membership_level']
        .map(MEMBERSHIP_LEVELS)
        .astype(int)
    )

    nominal = [
        'city_tier',
        'cuisine_category',
        'payment_mode',
        'weather'
    ]

    x = pd.get_dummies(
        x,
        columns=nominal,
        dtype=int
    )

    return x.drop(
        columns=['order_date'],
        errors='ignore'
    )
