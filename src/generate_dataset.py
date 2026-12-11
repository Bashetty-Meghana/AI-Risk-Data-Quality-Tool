"""Synthetic customer dataset generator with realistic data quality anomalies."""

from __future__ import annotations

from pathlib import Path
import random
import pandas as pd

DEFAULT_NAMES = [
    "Rahul",
    "Meghana",
    "Priya",
    "Arjun",
    "Kiran",
    "Sneha",
    "Ravi",
    "Anjali",
    "John",
    "Pooja",
]
DEFAULT_CITIES = ["Hyderabad", "Bangalore", "Chennai", "Mumbai", "Delhi"]
DEFAULT_ACCOUNT_TYPES = ["Savings", "Current"]


def generate_customer_dataset(
    num_records: int = 100,
    seed: int | None = 42,
    inject_issues: bool = True,
) -> pd.DataFrame:
    """Generate a synthetic customer DataFrame with optional data quality issues.

    Args:
        num_records: Number of customer rows to generate (must be >= 1).
        seed: Optional random seed for reproducibility.
        inject_issues: Whether to inject missing values, duplicates, invalid
            ages/salaries/emails, and an unusual transaction amount.

    Returns:
        Generated customer DataFrame.
    """
    if num_records < 1:
        raise ValueError("num_records must be at least 1.")

    rng = random.Random(seed)
    records = [
        {
            "customer_id": f"C{i:03d}",
            "name": rng.choice(DEFAULT_NAMES),
            "age": rng.randint(18, 65),
            "salary": rng.randint(20000, 100000),
            "account_balance": rng.randint(5000, 500000),
            "transaction_amount": rng.randint(100, 50000),
            "city": rng.choice(DEFAULT_CITIES),
            "account_type": rng.choice(DEFAULT_ACCOUNT_TYPES),
            "email": f"customer{i}@gmail.com",
        }
        for i in range(1, num_records + 1)
    ]

    df = pd.DataFrame(records)

    if inject_issues and num_records >= 61:
        df.loc[5, "age"] = None
        df.loc[10, "salary"] = None
        df.loc[20] = df.loc[19]
        df.loc[30, "age"] = -5
        df.loc[40, "salary"] = -1000
        df.loc[50, "email"] = "rahul@gmail"
        df.loc[60, "transaction_amount"] = 900000

    return df


def save_dataset(df: pd.DataFrame, output_path: Path | str | None = None) -> Path:
    """Save a generated DataFrame to CSV."""
    project_root = Path(__file__).resolve().parent.parent
    target = (
        Path(output_path)
        if output_path is not None
        else project_root / "data" / "customer_data.csv"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


def main() -> None:
    """Generate and persist the default synthetic customer dataset."""
    df = generate_customer_dataset()
    output_path = save_dataset(df)
    print(f"Dataset created successfully at: {output_path}")
    print(f"Total records: {len(df)}")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
