"""Customer risk classification combining rule-based quality checks and ML anomalies."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

try:
    from src.anomaly_detection import DEFAULT_CONTAMINATION, detect_anomalies
    from src.quality_checks import (
        DEFAULT_TRANSACTION_THRESHOLD,
        REQUIRED_COLUMNS,
        get_duplicate_mask,
        get_invalid_age_mask,
        get_invalid_email_mask,
        get_invalid_salary_mask,
        get_unusual_transaction_mask,
        run_all_checks,
        validate_dataframe,
    )
except ImportError:
    from anomaly_detection import DEFAULT_CONTAMINATION, detect_anomalies
    from quality_checks import (
        DEFAULT_TRANSACTION_THRESHOLD,
        REQUIRED_COLUMNS,
        get_duplicate_mask,
        get_invalid_age_mask,
        get_invalid_email_mask,
        get_invalid_salary_mask,
        get_unusual_transaction_mask,
        run_all_checks,
        validate_dataframe,
    )

DERIVED_COLUMNS = {
    "anomaly_prediction",
    "anomaly_score",
    "risk_level",
    "risk_reasons",
}


def classify_risk(
    df: pd.DataFrame,
    transaction_threshold: float = DEFAULT_TRANSACTION_THRESHOLD,
) -> pd.DataFrame:
    """Assign High, Medium, or Low risk level to each customer record.

    Priority rules:
        - High risk always overrides Medium risk.
        - High risk triggers: Invalid Age, Invalid Salary, Unusual Transaction,
          or ML Statistical Anomaly (anomaly_prediction == -1).
        - Medium risk triggers: Missing Value in core columns, Duplicate Record,
          or Invalid Email format.
        - Low risk: No rule-based or ML issues detected.

    Args:
        df: Customer DataFrame (optionally containing ``anomaly_prediction``).
        transaction_threshold: Upper transaction threshold for High risk.

    Returns:
        Copy of df with ``risk_level`` and ``risk_reasons`` columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    if df.empty:
        result = df.copy()
        result["risk_level"] = pd.Series(dtype="object")
        result["risk_reasons"] = pd.Series(dtype="object")
        return result

    result = df.copy()
    index = result.index

    # Inspect only source/core columns when checking missingness & duplicates
    # so derived assessment columns never skew rule evaluation.
    source_columns = [col for col in result.columns if col not in DERIVED_COLUMNS]
    core_columns = [
        col for col in REQUIRED_COLUMNS if col in source_columns
    ] or source_columns

    # Medium risk masks
    missing_mask = (
        result[core_columns].isnull().any(axis=1)
        if core_columns
        else pd.Series(False, index=index)
    )
    duplicate_mask = (
        get_duplicate_mask(result[source_columns])
        if source_columns
        else pd.Series(False, index=index)
    )
    invalid_email_mask = (
        get_invalid_email_mask(result)
        if "email" in result.columns
        else pd.Series(False, index=index)
    )

    # High risk masks
    invalid_age_mask = (
        get_invalid_age_mask(result)
        if "age" in result.columns
        else pd.Series(False, index=index)
    )
    invalid_salary_mask = (
        get_invalid_salary_mask(result)
        if "salary" in result.columns
        else pd.Series(False, index=index)
    )
    unusual_tx_mask = (
        get_unusual_transaction_mask(result, threshold=transaction_threshold)
        if "transaction_amount" in result.columns
        else pd.Series(False, index=index)
    )
    anomaly_mask = (
        (result["anomaly_prediction"] == -1)
        if "anomaly_prediction" in result.columns
        else pd.Series(False, index=index)
    )

    high_mask = (
        invalid_age_mask
        | invalid_salary_mask
        | unusual_tx_mask
        | anomaly_mask
    )
    medium_mask = missing_mask | duplicate_mask | invalid_email_mask

    # High risk takes strict priority over Medium risk
    result["risk_level"] = np.select(
        [high_mask, medium_mask],
        ["High", "Medium"],
        default="Low",
    )

    reason_masks = [
        ("Invalid Age", invalid_age_mask),
        ("Invalid Salary", invalid_salary_mask),
        ("Unusual Transaction", unusual_tx_mask),
        ("ML Anomaly (Review Recommended)", anomaly_mask),
        ("Missing Value", missing_mask),
        ("Duplicate Record", duplicate_mask),
        ("Invalid Email", invalid_email_mask),
    ]

    reasons_list: list[str] = []
    for idx in index:
        row_reasons = [label for label, mask in reason_masks if bool(mask.loc[idx])]
        reasons_list.append("; ".join(row_reasons) if row_reasons else "No Issues")

    result["risk_reasons"] = reasons_list
    return result


def run_risk_pipeline(
    df: pd.DataFrame,
    contamination: float = DEFAULT_CONTAMINATION,
    transaction_threshold: float = DEFAULT_TRANSACTION_THRESHOLD,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run full validation, quality checks, Isolation Forest, and risk scoring.

    Args:
        df: Raw customer dataset DataFrame.
        contamination: Isolation Forest contamination parameter.
        transaction_threshold: Transaction amount threshold for High risk.
        random_state: Deterministic seed for Isolation Forest.

    Returns:
        Tuple of (assessed_df, quality_issues_list).
    """
    clean_df = validate_dataframe(df)
    quality_issues = run_all_checks(
        clean_df, transaction_threshold=transaction_threshold
    )
    anomaly_df = detect_anomalies(
        clean_df,
        contamination=contamination,
        random_state=random_state,
    )
    assessed_df = classify_risk(
        anomaly_df, transaction_threshold=transaction_threshold
    )
    return assessed_df, quality_issues


def summarize_risk(df: pd.DataFrame) -> dict:
    """Summarize customer risk distribution and ML anomaly metrics."""
    if "risk_level" not in df.columns:
        raise ValueError("DataFrame must contain 'risk_level' column.")

    total = len(df)
    high = int((df["risk_level"] == "High").sum())
    medium = int((df["risk_level"] == "Medium").sum())
    low = int((df["risk_level"] == "Low").sum())
    anomalies = (
        int((df["anomaly_prediction"] == -1).sum())
        if "anomaly_prediction" in df.columns
        else 0
    )

    return {
        "total_customers": total,
        "high_risk": high,
        "medium_risk": medium,
        "low_risk": low,
        "ml_anomalies": anomalies,
        "high_pct": round((high / total) * 100, 1) if total > 0 else 0.0,
        "medium_pct": round((medium / total) * 100, 1) if total > 0 else 0.0,
        "low_pct": round((low / total) * 100, 1) if total > 0 else 0.0,
    }


def save_risk_report(
    df: pd.DataFrame,
    output_path: Path | str | None = None,
) -> Path:
    """Persist the risk assessment DataFrame to a CSV report file."""
    project_root = Path(__file__).resolve().parent.parent
    target = (
        Path(output_path)
        if output_path is not None
        else project_root / "reports" / "customer_risk_report.csv"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def main() -> None:
    """Execute end-to-end risk assessment on the default customer dataset."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "customer_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Default dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    assessed_df, quality_issues = run_risk_pipeline(df)
    summary = summarize_risk(assessed_df)
    report_path = save_risk_report(assessed_df)

    print("Customer Risk Assessment Pipeline Complete")
    print(f"Total Customers : {summary['total_customers']}")
    print(f"High Risk       : {summary['high_risk']} ({summary['high_pct']}%)")
    print(f"Medium Risk     : {summary['medium_risk']} ({summary['medium_pct']}%)")
    print(f"Low Risk        : {summary['low_risk']} ({summary['low_pct']}%)")
    print(f"ML Anomalies    : {summary['ml_anomalies']} (statistical outliers for review)")
    print(f"Quality Issues  : {len(quality_issues)} issue groups detected")
    print(f"Saved Report    : {report_path}")


if __name__ == "__main__":
    main()
