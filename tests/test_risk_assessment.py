"""Unit tests for customer risk classification and pipeline integration."""

import pandas as pd

from src.risk_assessment import (
    classify_risk,
    run_risk_pipeline,
    summarize_risk,
)


def test_classify_risk_low_for_clean_records(clean_customer_df):
    df = clean_customer_df.copy()
    df["anomaly_prediction"] = 1
    assessed = classify_risk(df)

    assert (assessed["risk_level"] == "Low").all()
    assert (assessed["risk_reasons"] == "No Issues").all()


def test_classify_risk_high_triggers(clean_customer_df):
    df = clean_customer_df.iloc[:4].copy()
    df["anomaly_prediction"] = 1
    df.loc[0, "age"] = 16  # Invalid Age -> High
    df.loc[1, "salary"] = 0  # Invalid Salary -> High
    df.loc[2, "transaction_amount"] = 250000  # Unusual Transaction -> High
    df.loc[3, "anomaly_prediction"] = -1  # ML Anomaly -> High

    assessed = classify_risk(df)
    assert list(assessed["risk_level"]) == ["High", "High", "High", "High"]
    assert "Invalid Age" in assessed.loc[0, "risk_reasons"]
    assert "Invalid Salary" in assessed.loc[1, "risk_reasons"]
    assert "Unusual Transaction" in assessed.loc[2, "risk_reasons"]
    assert "ML Anomaly" in assessed.loc[3, "risk_reasons"]


def test_classify_risk_medium_triggers(clean_customer_df):
    df = clean_customer_df.iloc[:3].copy()
    df["anomaly_prediction"] = 1
    df.loc[0, "age"] = None  # Missing Value -> Medium
    df.loc[1, "email"] = "bad-email"  # Invalid Email -> Medium
    # Create an exact duplicate of row 2
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)

    assessed = classify_risk(df)
    assert list(assessed["risk_level"]) == ["Medium", "Medium", "Medium", "Medium"]
    assert "Missing Value" in assessed.loc[0, "risk_reasons"]
    assert "Invalid Email" in assessed.loc[1, "risk_reasons"]
    assert "Duplicate Record" in assessed.loc[2, "risk_reasons"]
    assert "Duplicate Record" in assessed.loc[3, "risk_reasons"]


def test_high_risk_takes_priority_over_medium_risk(clean_customer_df):
    df = clean_customer_df.iloc[:3].copy()
    df["anomaly_prediction"] = 1

    # Row 0: Invalid Age (High) + Invalid Email (Medium) -> must be High
    df.loc[0, "age"] = -10
    df.loc[0, "email"] = "invalid@"

    # Row 1: ML Anomaly (High) + Missing Salary (Medium) -> must be High
    df.loc[1, "salary"] = None
    df.loc[1, "anomaly_prediction"] = -1

    # Row 2: Invalid Salary (High) + Duplicate (Medium) -> must be High
    df.loc[2, "salary"] = -500
    df = pd.concat([df, df.iloc[[2]]], ignore_index=True)

    assessed = classify_risk(df)
    assert (assessed["risk_level"] == "High").all()
    assert "Invalid Age" in assessed.loc[0, "risk_reasons"]
    assert "Invalid Email" in assessed.loc[0, "risk_reasons"]
    assert "ML Anomaly" in assessed.loc[1, "risk_reasons"]
    assert "Missing Value" in assessed.loc[1, "risk_reasons"]
    assert "Invalid Salary" in assessed.loc[2, "risk_reasons"]
    assert "Duplicate Record" in assessed.loc[2, "risk_reasons"]


def test_classify_risk_edge_cases(clean_customer_df):
    # Empty DataFrame returns empty with risk columns
    empty = clean_customer_df.iloc[0:0]
    assessed_empty = classify_risk(empty)
    assert assessed_empty.empty
    assert "risk_level" in assessed_empty.columns
    assert "risk_reasons" in assessed_empty.columns

    # Works even without anomaly_prediction column
    no_ml = clean_customer_df.copy()
    assessed_no_ml = classify_risk(no_ml)
    assert (assessed_no_ml["risk_level"] == "Low").all()


def test_run_risk_pipeline_and_summary(normal_cluster_with_outlier_df):
    df = normal_cluster_with_outlier_df.copy()
    df.loc[0, "email"] = "not-valid"  # Medium
    df.loc[1, "age"] = 120  # High

    assessed, issues = run_risk_pipeline(df, contamination=0.05, random_state=42)
    summary = summarize_risk(assessed)

    assert len(assessed) == len(df)
    assert len(issues) >= 2
    assert assessed.loc[0, "risk_level"] == "Medium"
    assert assessed.loc[1, "risk_level"] == "High"
    assert assessed.loc[assessed["customer_id"] == "OUT01", "risk_level"].iloc[0] == "High"
    assert summary["total_customers"] == len(df)
    assert (
        summary["high_risk"] + summary["medium_risk"] + summary["low_risk"]
        == summary["total_customers"]
    )
