
from pathlib import Path

import joblib
import pandas as pd

from .features import build_features


ROOT = Path(__file__).resolve().parents[1]
RISK_THRESHOLD = 0.20

REQUIRED_PREDICTION_COLUMNS = [
    'order_id',
    'customer_id',
    'order_date',
    'order_hour',
    'city',
    'city_tier',
    'cuisine_category',
    'membership_level',
    'payment_mode',
    'weather',
    'items_count',
    'order_value_inr',
    'delivery_distance_km',
    'promised_eta_min',
    'actual_delivery_min',
    'restaurant_rating',
    'customer_age',
    'customer_tenure_days',
    'orders_last_90d',
    'avg_order_value_inr'
]


def validate_prediction_input(df):
    """Validate one or more orders before prediction."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Prediction input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Prediction input is empty.")

    missing = [
        column for column in REQUIRED_PREDICTION_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Prediction input is missing required columns: {missing}"
        )

    for column in ['order_id', 'customer_id']:
        if df[column].isna().any():
            raise ValueError(
                f"Prediction input contains missing {column} values."
            )

        if df[column].astype(str).str.strip().eq('').any():
            raise ValueError(
                f"Prediction input contains empty {column} values."
            )

    if df['order_id'].duplicated().any():
        raise ValueError("Prediction input contains duplicate order IDs.")

    return True


def load_model(version='v2'):
    """Load a supported trained model."""

    if version not in ('v1', 'v2'):
        raise ValueError("version must be 'v1' or 'v2'.")

    model_path = ROOT / 'models' / f'model_{version}.pkl'

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    artifact = joblib.load(model_path)

    if not isinstance(artifact, dict):
        raise ValueError("Invalid model artifact format.")

    if 'pipeline' not in artifact or 'features' not in artifact:
        raise ValueError(
            "Model artifact must contain 'pipeline' and 'features'."
        )

    return artifact


def _load_customer_segments():
    """Load customer-to-segment mappings."""

    path = ROOT / 'data' / 'processed' / 'customer_segments.csv'

    if not path.exists():
        raise FileNotFoundError(
            "Customer segments file not found. Run model training first."
        )

    segments = pd.read_csv(path)

    required = {'customer_id', 'segment'}

    if not required.issubset(segments.columns):
        raise ValueError(
            "Customer segments file must contain customer_id and segment."
        )

    if segments['customer_id'].isna().any():
        raise ValueError(
            "Customer segments contain missing customer IDs."
        )

    if segments['customer_id'].duplicated().any():
        raise ValueError(
            "Customer segments contain duplicate customer IDs."
        )

    return segments


def _prepare(order_dict):
    """Prepare one order for model prediction."""

    if not isinstance(order_dict, dict):
        raise TypeError("Order input must be a dictionary.")

    row = pd.DataFrame([order_dict])

    validate_prediction_input(row)

    features = build_features(row)

    segments = _load_customer_segments()

    features = features.merge(
        segments,
        on='customer_id',
        how='left',
        validate='many_to_one'
    )

    features['segment'] = (
        features['segment']
        .fillna(-1)
        .astype(str)
    )

    return features


def predict_one(order_dict):
    """Predict refund risk for a single order."""

    artifact = load_model('v2')
    model = artifact['pipeline']

    features = _prepare(order_dict)

    features = features.reindex(
        columns=artifact['features'],
        fill_value=0
    )

    probability = float(
        model.predict_proba(features)[0, 1]
    )

    return {
        'risk_probability': probability,
        'threshold': RISK_THRESHOLD,
        'flag': bool(probability >= RISK_THRESHOLD)
    }


def predict_batch(input_csv, output_csv):
    """Predict refund risk for all orders in a CSV file."""

    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Prediction input file not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    validate_prediction_input(df)

    features = build_features(df)

    segments = _load_customer_segments()

    features = features.merge(
        segments,
        on='customer_id',
        how='left',
        validate='many_to_one'
    )

    features['segment'] = (
        features['segment']
        .fillna(-1)
        .astype(str)
    )

    artifact = load_model('v2')
    model = artifact['pipeline']

    features = features.reindex(
        columns=artifact['features'],
        fill_value=0
    )

    probabilities = model.predict_proba(features)[:, 1]

    output = df[['order_id']].copy()
    output['risk_probability'] = probabilities
    output['flag'] = probabilities >= RISK_THRESHOLD

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output.to_csv(output_path, index=False)

    return output
