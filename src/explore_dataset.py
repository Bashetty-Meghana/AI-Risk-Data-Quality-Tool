"""Exploratory data analysis helpers for customer datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def explore_dataset(df: pd.DataFrame) -> dict:
    """Compute structural, statistical, missing-value, and duplicate summaries.

    Args:
        df: Customer dataset DataFrame.

    Returns:
        Dictionary containing shape, columns, missing counts, duplicate count,
        and summary statistics.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {
            col: int(count) for col, count in df.isnull().sum().items()
        },
        "duplicate_count": int(df.duplicated().sum()),
        "summary_stats": df.describe(include="all"),
    }


def main() -> None:
    """Run exploratory analysis on the default customer dataset."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "data" / "customer_data.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(f"Default dataset not found at: {dataset_path}")

    df = pd.read_csv(dataset_path)
    profile = explore_dataset(df)

    print("FIRST 5 RECORDS")
    print(df.head().to_string(index=False))
    print("\nDATASET SHAPE:", profile["shape"])
    print("\nMISSING VALUES")
    for col, count in profile["missing_values"].items():
        print(f"  {col}: {count}")
    print("\nDUPLICATE RECORDS:", profile["duplicate_count"])
    print("\nSTATISTICAL SUMMARY")
    print(df.describe())


if __name__ == "__main__":
    main()
