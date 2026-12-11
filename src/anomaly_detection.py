"""Machine learning anomaly detection using Scikit-learn Isolation Forest."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.ensemble import IsolationForest

ANOMALY_FEATURES: list[str] = [
    "salary",
    "account_balance",
    "transaction_amount",
]

DEFAULT_CONTAMINATION = 0.05
DEFAULT_N_ESTIMATORS = 100
DEFAULT_RANDOM_STATE = 42


def prepare_anomaly_features(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Extract, coerce, and median-impute numerical features for Isolation Forest.

    Args:
        df: Input customer DataFrame.
        feature_columns: Numerical columns used as model inputs.

    Returns:
        Cleaned numerical DataFrame with no missing values.

    Raises:
        ValueError: If DataFrame is empty, required columns are missing, or
            an entire feature column contains only null/non-numeric values.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Cannot run anomaly detection on an empty dataset.")

    cols = feature_columns or ANOMALY_FEATURES
    missing_cols = [col for col in cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Missing required feature columns for anomaly detection: "
            + ", ".join(missing_cols)
        )

    features = df[cols].copy()
    for col in cols:
        features[col] = pd.to_numeric(features[col], errors="coerce")
        if features[col].isna().all():
            raise ValueError(
                f"Feature column '{col}' contains no usable numeric values."
            )

    medians = features.median()
    return features.fillna(medians)


def detect_anomalies(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Detect statistical behavioral anomalies using Isolation Forest.

    Note:
        Model predictions (-1) indicate statistical outliers for review and
        must NOT be interpreted as confirmed fraud.

    Args:
        df: Customer dataset DataFrame.
        feature_columns: Feature columns for model training and scoring.
        contamination: Expected proportion of outliers in (0, 0.5].
        n_estimators: Number of isolation trees.
        random_state: Seed for deterministic predictions.

    Returns:
        Copy of df with ``anomaly_prediction`` (1 normal, -1 outlier) and
        ``anomaly_score`` (higher = more normal, negative = more anomalous).
    """
    if not (0 < contamination <= 0.5):
        raise ValueError("contamination must be in the interval (0, 0.5].")

    features_clean = prepare_anomaly_features(df, feature_columns=feature_columns)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(features_clean)

    result = df.copy()
    result["anomaly_prediction"] = model.predict(features_clean)
    result["anomaly_score"] = model.decision_function(features_clean)
    return result


def get_anomaly_summary(df: pd.DataFrame) -> dict:
    """Compute summary statistics from an anomaly-scored DataFrame."""
    if "anomaly_prediction" not in df.columns or "anomaly_score" not in df.columns:
        raise ValueError(
            "DataFrame must contain 'anomaly_prediction' and 'anomaly_score'."
        )

    total = len(df)
    anomaly_count = int((df["anomaly_prediction"] == -1).sum())
    normal_count = int((df["anomaly_prediction"] == 1).sum())
    rate = round((anomaly_count / total) * 100, 2) if total > 0 else 0.0

    return {
        "total_records": total,
        "anomaly_count": anomaly_count,
        "normal_count": normal_count,
        "anomaly_rate_pct": rate,
        "min_score": float(df["anomaly_score"].min()) if total > 0 else 0.0,
        "max_score": float(df["anomaly_score"].max()) if total > 0 else 0.0,
    }


def main() -> None:
    """Run standalone Isolation Forest anomaly detection on the default dataset."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "customer_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Default dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    scored_df = detect_anomalies(df)
    summary = get_anomaly_summary(scored_df)
    anomalies = scored_df[scored_df["anomaly_prediction"] == -1]

    print("Isolation Forest Anomaly Detection Report")
    print("Note: ML anomalies indicate statistical outliers for review, not confirmed fraud.")
    print(f"Total Records: {summary['total_records']}")
    print(f"Anomalies Detected: {summary['anomaly_count']} ({summary['anomaly_rate_pct']}%)")

    display_cols = [
        col
        for col in [
            "customer_id",
            "salary",
            "account_balance",
            "transaction_amount",
            "anomaly_score",
        ]
        if col in anomalies.columns
    ]
    if not anomalies.empty:
        print("\nFlagged Statistical Outliers:")
        print(anomalies[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()
