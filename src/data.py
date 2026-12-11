
from pathlib import Path
import pandas as pd

REQUIRED_ORDER_COLUMNS = [
    'order_id',
    'order_date',
    'restaurant_rating',
    'customer_age',
    'order_value_inr'
]

NUMERIC_COLUMNS = [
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
    """Generate descriptive statistics and data-quality checks."""

    numeric = df.select_dtypes(include='number')

    missing = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())

    duplicate_order_ids = (
        int(df['order_id'].duplicated().sum())
        if 'order_id' in df.columns else None
    )

    missing_order_ids = (
        int(df['order_id'].isna().sum())
        if 'order_id' in df.columns else None
    )

    invalid_numeric_values = {}

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            converted = pd.to_numeric(df[column], errors='coerce')
            invalid_count = int(
                (df[column].notna() & converted.isna()).sum()
            )
            invalid_numeric_values[column] = invalid_count

    invalid_order_dates = None

    if 'order_date' in df.columns:
        parsed_dates = pd.to_datetime(
            df['order_date'],
            format='%d-%m-%Y',
            errors='coerce'
        )

        invalid_order_dates = int(
            (df['order_date'].notna() & parsed_dates.isna()).sum()
        )

    domain_violations = {}

    if 'restaurant_rating' in df.columns:
        rating = pd.to_numeric(
            df['restaurant_rating'], errors='coerce'
        )
        domain_violations['restaurant_rating_out_of_range'] = int(
            ((rating < 0) | (rating > 5)).sum()
        )

    if 'customer_age' in df.columns:
        age = pd.to_numeric(
            df['customer_age'], errors='coerce'
        )
        domain_violations['customer_age_out_of_range'] = int(
            ((age < 0) | (age > 120)).sum()
        )

    if 'order_value_inr' in df.columns:
        value = pd.to_numeric(
            df['order_value_inr'], errors='coerce'
        )
        domain_violations['negative_order_values'] = int(
            (value < 0).sum()
        )

    issues = []

    if missing.sum() > 0:
        issues.append('Dataset contains missing values.')

    if duplicate_rows > 0:
        issues.append('Dataset contains duplicate rows.')

    if duplicate_order_ids and duplicate_order_ids > 0:
        issues.append('Dataset contains duplicate order IDs.')

    if missing_order_ids and missing_order_ids > 0:
        issues.append('Dataset contains missing order IDs.')

    if any(invalid_numeric_values.values()):
        issues.append('Dataset contains invalid numeric values.')

    if invalid_order_dates and invalid_order_dates > 0:
        issues.append('Dataset contains invalid order dates.')

    if any(domain_violations.values()):
        issues.append('Dataset contains values outside expected ranges.')

    quality_summary = {
        'total_rows': int(len(df)),
        'total_columns': int(len(df.columns)),
        'missing_cells': int(missing.sum()),
        'duplicate_rows': duplicate_rows,
        'duplicate_order_ids': duplicate_order_ids,
        'missing_order_ids': missing_order_ids,
        'invalid_order_dates': invalid_order_dates,
        'invalid_numeric_values': invalid_numeric_values,
        'domain_violations': domain_violations,
        'issue_count': len(issues),
        'issues': issues,
        'status': 'PASS' if not issues else 'REVIEW REQUIRED'
    }

    return {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str),
        'missing': missing,
        'duplicate_rows': duplicate_rows,
        'describe': numeric.describe().T,
        'quality_summary': quality_summary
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

    audit = audit_orders(df)
    print("DATA QUALITY SUMMARY")
    print(audit['quality_summary'])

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