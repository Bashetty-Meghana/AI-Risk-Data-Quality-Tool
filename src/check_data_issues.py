"""CLI utility to inspect detailed row-level data quality issues."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

try:
    from src.quality_checks import (
        get_duplicate_mask,
        get_invalid_age_mask,
        get_invalid_email_mask,
        get_invalid_salary_mask,
        get_unusual_transaction_mask,
        run_all_checks,
        validate_dataframe,
    )
except ImportError:
    from quality_checks import (
        get_duplicate_mask,
        get_invalid_age_mask,
        get_invalid_email_mask,
        get_invalid_salary_mask,
        get_unusual_transaction_mask,
        run_all_checks,
        validate_dataframe,
    )


def inspect_detailed_issues(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return row-level DataFrames categorized by data quality issue type."""
    clean_df = validate_dataframe(df)
    return {
        "missing_values": clean_df[clean_df.isnull().any(axis=1)],
        "duplicates": clean_df[get_duplicate_mask(clean_df)],
        "invalid_ages": clean_df[get_invalid_age_mask(clean_df)],
        "invalid_salaries": clean_df[get_invalid_salary_mask(clean_df)],
        "invalid_emails": clean_df[get_invalid_email_mask(clean_df)],
        "unusual_transactions": clean_df[get_unusual_transaction_mask(clean_df)],
    }


def main() -> None:
    """Inspect and print data quality issues in the default dataset."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "customer_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Default dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    summary_issues = run_all_checks(df)
    detailed = inspect_detailed_issues(df)

    print("DATA QUALITY SUMMARY")
    for issue in summary_issues:
        print(issue)

    for label, subset in detailed.items():
        print(f"\n{label.upper()} ({len(subset)} rows)")
        if not subset.empty:
            print(subset.to_string(index=False))


if __name__ == "__main__":
    main()
