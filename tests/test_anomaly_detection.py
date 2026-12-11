"""Unit tests for Isolation Forest anomaly detection."""

import pandas as pd
import pytest

from src.anomaly_detection import (
    detect_anomalies,
    get_anomaly_summary,
    prepare_anomaly_features,
)


def test_detect_anomalies_output_structure_and_outlier(normal_cluster_with_outlier_df):
    original = normal_cluster_with_outlier_df.copy()
    result = detect_anomalies(
        original, contamination=0.05, random_state=42
    )

    # Does not mutate input DataFrame
    assert "anomaly_prediction" not in original.columns
    assert "anomaly_score" not in original.columns

    # Expected columns and prediction values
    assert "anomaly_prediction" in result.columns
    assert "anomaly_score" in result.columns
    assert set(result["anomaly_prediction"].unique()).issubset({-1, 1})
    assert pd.api.types.is_numeric_dtype(result["anomaly_score"])

    # The extreme 9.5M transaction outlier must be flagged as -1
    outlier_row = result.loc[result["customer_id"] == "OUT01"].iloc[0]
    assert outlier_row["anomaly_prediction"] == -1
    assert outlier_row["anomaly_score"] < result["anomaly_score"].median()


def test_detect_anomalies_handles_missing_numerical_values(normal_cluster_with_outlier_df):
    df = normal_cluster_with_outlier_df.copy()
    df.loc[0, "salary"] = None
    df.loc[1, "account_balance"] = None
    df.loc[2, "transaction_amount"] = None

    cleaned = prepare_anomaly_features(df)
    assert not cleaned.isnull().any().any()

    result = detect_anomalies(df, contamination=0.05, random_state=42)
    assert len(result) == len(df)
    assert not result["anomaly_score"].isnull().any()


def test_prepare_anomaly_features_rejects_all_null_column(clean_customer_df):
    df = clean_customer_df.copy()
    df["salary"] = None

    with pytest.raises(ValueError, match="no usable numeric values"):
        prepare_anomaly_features(df)


def test_detect_anomalies_rejects_invalid_contamination_and_empty(clean_customer_df):
    with pytest.raises(ValueError, match="contamination"):
        detect_anomalies(clean_customer_df, contamination=0.8)

    with pytest.raises(ValueError, match="empty"):
        detect_anomalies(clean_customer_df.iloc[0:0])


def test_get_anomaly_summary_counts(normal_cluster_with_outlier_df):
    scored = detect_anomalies(
        normal_cluster_with_outlier_df, contamination=0.05, random_state=42
    )
    summary = get_anomaly_summary(scored)

    assert summary["total_records"] == 20
    assert summary["anomaly_count"] >= 1
    assert summary["anomaly_count"] + summary["normal_count"] == 20
    assert 0.0 <= summary["anomaly_rate_pct"] <= 100.0
