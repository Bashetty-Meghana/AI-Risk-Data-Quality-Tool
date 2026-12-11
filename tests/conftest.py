"""Shared pytest fixtures using small temporary in-memory DataFrames."""

import pandas as pd
import pytest


@pytest.fixture
def clean_customer_df() -> pd.DataFrame:
    """Return a small clean DataFrame with valid records and no issues."""
    return pd.DataFrame(
        [
            {
                "customer_id": "C001",
                "name": "Aarav",
                "age": 30,
                "salary": 55000,
                "account_balance": 150000,
                "transaction_amount": 12000,
                "city": "Hyderabad",
                "account_type": "Savings",
                "email": "aarav@example.com",
            },
            {
                "customer_id": "C002",
                "name": "Diya",
                "age": 42,
                "salary": 72000,
                "account_balance": 210000,
                "transaction_amount": 18000,
                "city": "Bangalore",
                "account_type": "Current",
                "email": "diya@example.com",
            },
            {
                "customer_id": "C003",
                "name": "Kiran",
                "age": 28,
                "salary": 61000,
                "account_balance": 175000,
                "transaction_amount": 15000,
                "city": "Chennai",
                "account_type": "Savings",
                "email": "kiran@example.com",
            },
            {
                "customer_id": "C004",
                "name": "Sneha",
                "age": 35,
                "salary": 68000,
                "account_balance": 195000,
                "transaction_amount": 14000,
                "city": "Mumbai",
                "account_type": "Current",
                "email": "sneha@example.com",
            },
            {
                "customer_id": "C005",
                "name": "Ravi",
                "age": 50,
                "salary": 80000,
                "account_balance": 260000,
                "transaction_amount": 22000,
                "city": "Delhi",
                "account_type": "Savings",
                "email": "ravi@example.com",
            },
        ]
    )


@pytest.fixture
def normal_cluster_with_outlier_df() -> pd.DataFrame:
    """Return a deterministic DataFrame with 19 normal rows and 1 extreme outlier."""
    rows = [
        {
            "customer_id": f"N{i:02d}",
            "name": f"User{i}",
            "age": 30 + (i % 10),
            "salary": 50000 + (i * 500),
            "account_balance": 150000 + (i * 2000),
            "transaction_amount": 10000 + (i * 300),
            "city": "Hyderabad",
            "account_type": "Savings",
            "email": f"user{i}@example.com",
        }
        for i in range(1, 20)
    ]
    rows.append(
        {
            "customer_id": "OUT01",
            "name": "ExtremeOutlier",
            "age": 36,
            "salary": 55000,
            "account_balance": 170000,
            "transaction_amount": 9500000,
            "city": "Mumbai",
            "account_type": "Current",
            "email": "outlier@example.com",
        }
    )
    return pd.DataFrame(rows)
