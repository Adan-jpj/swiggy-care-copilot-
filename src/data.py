
from pathlib import Path
import pandas as pd

REQUIRED_ORDER_COLUMNS = [
    'order_id',
    'order_date',
    'restaurant_rating',
    'customer_age',
    'order_value_inr'
]

def validate_orders(df):
    """Validate the structure and essential fields of an orders dataset."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Orders data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Orders dataset is empty.")

    missing_columns = [
        col for col in REQUIRED_ORDER_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Orders dataset is missing required columns: {missing_columns}"
        )

    if df['order_id'].isna().any():
        raise ValueError("Orders dataset contains missing order IDs.")

    return True

def read_orders(path):
    return pd.read_csv(path)

def read_tickets(path):
    return pd.read_csv(path)

def audit_orders(df):
    numeric = df.select_dtypes(include='number')
    return {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str),
        'missing': df.isna().sum(),
        'duplicate_rows': int(df.duplicated().sum()),
        'describe': numeric.describe().T
    }

def clean_orders(df):
    validate_orders(df)

    out = df.drop_duplicates(keep='first').copy()
    out['order_date'] = pd.to_datetime(
        out['order_date'],
        format='%d-%m-%Y',
        errors='raise'
    )

    # Median is robust to skew and outliers.
    out['restaurant_rating'] = out['restaurant_rating'].fillna(
        out['restaurant_rating'].median()
    )
    out['customer_age'] = out['customer_age'].fillna(
        out['customer_age'].median()
    )

    q1, q3 = out['order_value_inr'].quantile([.25, .75])
    iqr = q3 - q1

    out['is_high_value_order'] = (
        (out['order_value_inr'] < q1 - 1.5 * iqr) |
        (out['order_value_inr'] > q3 + 1.5 * iqr)
    ).astype(bool)

    return out.reset_index(drop=True)

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    df = read_orders(root / 'data/raw/orders.csv')
    clean = clean_orders(df)

    clean.to_csv(
        root / 'data/processed/orders_clean.csv',
        index=False
    )

    print(
        'cleaned',
        clean.shape,
        'missing',
        int(clean.isna().sum().sum()),
        'duplicate order ids',
        int(clean.order_id.duplicated().sum())
    )