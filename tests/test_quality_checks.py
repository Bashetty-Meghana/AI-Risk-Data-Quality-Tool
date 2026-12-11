"""Unit tests for rule-based data quality checks."""

import pandas as pd
import pytest

from src.quality_checks import (
    check_duplicates,
    check_invalid_age,
    check_invalid_email,
    check_invalid_salary,
    check_missing_values,
    check_unusual_transactions,
    run_all_checks,
    validate_dataframe,
)


def test_check_missing_values_detects_nulls():
    df = pd.DataFrame(
        {
            "customer_id": ["C1", "C2"],
            "age": [25, None],
            "salary": [None, 50000],
        }
    )
    issues = check_missing_values(df)
    by_col = {item["column"]: item for item in issues}

    assert len(issues) == 2
    assert by_col["age"]["issue_type"] == "Missing Value"
    assert by_col["age"]["count"] == 1
    assert by_col["age"]["risk"] == "Medium"
    assert by_col["salary"]["count"] == 1


def test_check_duplicates_detects_exact_duplicate_rows():
    row = {"customer_id": "C1", "name": "Ravi", "age": 30}
    df = pd.DataFrame([row, row, {"customer_id": "C2", "name": "Diya", "age": 28}])

    issues = check_duplicates(df)
    assert len(issues) == 1
    assert issues[0]["issue_type"] == "Duplicate Records"
    assert issues[0]["count"] == 1
    assert issues[0]["risk"] == "Medium"


def test_check_invalid_age_boundaries_and_missing():
    df = pd.DataFrame({"age": [17, 18, 65, 100, 101, -5, None]})
    issues = check_invalid_age(df)

    assert len(issues) == 1
    assert issues[0]["issue_type"] == "Invalid Age"
    assert issues[0]["count"] == 3  # 17, 101, -5 (None is missing, not invalid)
    assert issues[0]["risk"] == "High"


def test_check_invalid_salary_zero_negative_and_missing():
    df = pd.DataFrame({"salary": [0, -1500, 25000, None]})
    issues = check_invalid_salary(df)

    assert len(issues) == 1
    assert issues[0]["issue_type"] == "Invalid Salary"
    assert issues[0]["count"] == 2  # 0 and -1500
    assert issues[0]["risk"] == "High"


def test_check_invalid_email_formats_and_null_handling():
    df = pd.DataFrame(
        {
            "email": [
                "valid.user+1@gmail.com",
                "rahul@gmail",
                "missing_at_symbol.com",
                "   ",
                None,
            ]
        }
    )
    issues = check_invalid_email(df)

    assert len(issues) == 1
    assert issues[0]["issue_type"] == "Invalid Email"
    assert issues[0]["count"] == 3  # rahul@gmail, missing_at_symbol.com, whitespace
    assert issues[0]["risk"] == "Medium"


def test_check_unusual_transactions_threshold_and_negative():
    df = pd.DataFrame({"transaction_amount": [500, 100000, 100001, -200, None]})
    issues = check_unusual_transactions(df, threshold=100000)

    assert len(issues) == 1
    assert issues[0]["issue_type"] == "Unusual Transaction"
    assert issues[0]["count"] == 2  # 100001 and -200
    assert issues[0]["risk"] == "High"


def test_run_all_checks_clean_dataset_returns_empty(clean_customer_df):
    issues = run_all_checks(clean_customer_df)
    assert issues == []


def test_validate_dataframe_rejects_missing_columns_and_empty():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataframe(pd.DataFrame({"customer_id": ["C1"]}))

    with pytest.raises(ValueError, match="empty"):
        validate_dataframe(pd.DataFrame())
