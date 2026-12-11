"""Rule-based data quality validation checks for customer datasets."""

from __future__ import annotations

import re
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "customer_id",
    "name",
    "age",
    "salary",
    "account_balance",
    "transaction_amount",
    "city",
    "account_type",
    "email",
]

NUMERIC_COLUMNS: list[str] = [
    "age",
    "salary",
    "account_balance",
    "transaction_amount",
]

EMAIL_REGEX = re.compile(r"^[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}$")
MIN_VALID_AGE = 18
MAX_VALID_AGE = 100
DEFAULT_TRANSACTION_THRESHOLD = 100000.0


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Validate dataset structure and coerce expected numeric columns.

    Args:
        df: Input customer DataFrame.
        required_columns: Optional override of required column names.

    Returns:
        A defensive copy of the DataFrame with numeric columns coerced.

    Raises:
        ValueError: If input is not a DataFrame, is empty, or misses columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty. Please provide at least one record.")

    expected = required_columns or REQUIRED_COLUMNS
    missing_columns = [col for col in expected if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    cleaned = df.copy()
    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    return cleaned


def _require_column(df: pd.DataFrame, column: str) -> None:
    """Ensure a required column exists before running a column-specific check."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if column not in df.columns:
        raise ValueError(f"Required column '{column}' is missing from dataset.")


def get_invalid_age_mask(
    df: pd.DataFrame,
    min_age: int = MIN_VALID_AGE,
    max_age: int = MAX_VALID_AGE,
) -> pd.Series:
    """Return a boolean mask of rows with invalid (out-of-range) non-null ages."""
    _require_column(df, "age")
    ages = pd.to_numeric(df["age"], errors="coerce")
    return (ages < min_age) | (ages > max_age)


def get_invalid_salary_mask(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask of rows with non-positive non-null salaries."""
    _require_column(df, "salary")
    salaries = pd.to_numeric(df["salary"], errors="coerce")
    return salaries <= 0


def get_invalid_email_mask(df: pd.DataFrame) -> pd.Series:
    """Return a boolean mask of rows with non-null malformed email addresses."""
    _require_column(df, "email")
    emails = df["email"].astype("string")
    non_null_mask = emails.notna()
    stripped = emails.str.strip()
    matches_pattern = stripped.str.match(EMAIL_REGEX.pattern, na=False)
    return non_null_mask & ~matches_pattern


def get_unusual_transaction_mask(
    df: pd.DataFrame,
    threshold: float = DEFAULT_TRANSACTION_THRESHOLD,
) -> pd.Series:
    """Return a boolean mask of negative or unusually large transactions."""
    _require_column(df, "transaction_amount")
    amounts = pd.to_numeric(df["transaction_amount"], errors="coerce")
    return (amounts < 0) | (amounts > threshold)


def get_duplicate_mask(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> pd.Series:
    """Return a boolean mask marking all rows involved in exact duplicates."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if df.empty:
        return pd.Series(dtype=bool)
    return df.duplicated(subset=subset, keep=False)


def check_missing_values(df: pd.DataFrame) -> list[dict]:
    """Detect columns containing missing (NaN/None) values."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")

    issues: list[dict] = []
    for column in df.columns:
        missing_count = int(df[column].isnull().sum())
        if missing_count > 0:
            issues.append(
                {
                    "issue_type": "Missing Value",
                    "column": column,
                    "count": missing_count,
                    "risk": "Medium",
                }
            )
    return issues


def check_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
) -> list[dict]:
    """Detect exact duplicate customer records."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if df.empty:
        return []

    duplicate_count = int(df.duplicated(subset=subset).sum())
    if duplicate_count > 0:
        return [
            {
                "issue_type": "Duplicate Records",
                "column": "All Columns" if subset is None else ", ".join(subset),
                "count": duplicate_count,
                "risk": "Medium",
            }
        ]
    return []


def check_invalid_age(
    df: pd.DataFrame,
    min_age: int = MIN_VALID_AGE,
    max_age: int = MAX_VALID_AGE,
) -> list[dict]:
    """Detect ages outside the valid adult range [min_age, max_age]."""
    invalid_count = int(get_invalid_age_mask(df, min_age=min_age, max_age=max_age).sum())
    if invalid_count > 0:
        return [
            {
                "issue_type": "Invalid Age",
                "column": "age",
                "count": invalid_count,
                "risk": "High",
            }
        ]
    return []


def check_invalid_salary(df: pd.DataFrame) -> list[dict]:
    """Detect zero or negative salary values."""
    invalid_count = int(get_invalid_salary_mask(df).sum())
    if invalid_count > 0:
        return [
            {
                "issue_type": "Invalid Salary",
                "column": "salary",
                "count": invalid_count,
                "risk": "High",
            }
        ]
    return []


def check_invalid_email(df: pd.DataFrame) -> list[dict]:
    """Detect non-missing email addresses with invalid format."""
    invalid_count = int(get_invalid_email_mask(df).sum())
    if invalid_count > 0:
        return [
            {
                "issue_type": "Invalid Email",
                "column": "email",
                "count": invalid_count,
                "risk": "Medium",
            }
        ]
    return []


def check_unusual_transactions(
    df: pd.DataFrame,
    threshold: float = DEFAULT_TRANSACTION_THRESHOLD,
) -> list[dict]:
    """Detect negative transactions or transactions exceeding threshold."""
    unusual_count = int(
        get_unusual_transaction_mask(df, threshold=threshold).sum()
    )
    if unusual_count > 0:
        return [
            {
                "issue_type": "Unusual Transaction",
                "column": "transaction_amount",
                "count": unusual_count,
                "risk": "High",
            }
        ]
    return []


def run_all_checks(
    df: pd.DataFrame,
    transaction_threshold: float = DEFAULT_TRANSACTION_THRESHOLD,
) -> list[dict]:
    """Run all rule-based data quality checks on a customer DataFrame.

    Args:
        df: Customer dataset DataFrame.
        transaction_threshold: Upper bound above which transactions are flagged.

    Returns:
        List of issue summary dictionaries.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if df.empty:
        return []

    all_issues: list[dict] = []
    all_issues.extend(check_missing_values(df))
    all_issues.extend(check_duplicates(df))

    if "age" in df.columns:
        all_issues.extend(check_invalid_age(df))
    if "salary" in df.columns:
        all_issues.extend(check_invalid_salary(df))
    if "email" in df.columns:
        all_issues.extend(check_invalid_email(df))
    if "transaction_amount" in df.columns:
        all_issues.extend(
            check_unusual_transactions(df, threshold=transaction_threshold)
        )

    return all_issues
