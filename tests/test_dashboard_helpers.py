"""Tests for dashboard data loading, validation, and chart helpers."""

import io
import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from dashboard.app import (
    build_sample_csv_bytes,
    load_input_dataset,
    plot_anomaly_scatter,
    plot_anomaly_score_histogram,
    plot_quality_issues_chart,
    plot_risk_bar_chart,
    plot_risk_donut_chart,
)
from src.risk_assessment import run_risk_pipeline


class _NamedBytesIO(io.BytesIO):
    """In-memory file-like object mimicking Streamlit's UploadedFile."""

    def __init__(self, initial_bytes: bytes, name: str):
        super().__init__(initial_bytes)
        self.name = name


def test_build_sample_csv_bytes_passes_pipeline():
    raw_bytes = build_sample_csv_bytes()
    uploaded = _NamedBytesIO(raw_bytes, "sample.csv")
    df, label = load_input_dataset(uploaded)

    assert "sample.csv" in label
    assessed, _ = run_risk_pipeline(df, contamination=0.05, random_state=42)
    assert len(assessed) == len(df)
    assert "risk_level" in assessed.columns


def test_load_input_dataset_rejects_empty_and_invalid_encoding():
    empty_file = _NamedBytesIO(b"", "empty.csv")
    with pytest.raises(ValueError, match="empty"):
        load_input_dataset(empty_file)

    bad_utf8 = _NamedBytesIO(b"\xff\xfe\x00\x00", "bad.csv")
    with pytest.raises(ValueError, match="UTF-8|decode|empty|Malformed"):
        load_input_dataset(bad_utf8)


def test_load_input_dataset_default_dataset():
    df, label = load_input_dataset(None)
    assert "Default dataset" in label
    assert not df.empty


def test_dashboard_chart_helpers_render_cleanly(normal_cluster_with_outlier_df):
    assessed, issues = run_risk_pipeline(
        normal_cluster_with_outlier_df, contamination=0.05, random_state=42
    )
    risk_counts = assessed["risk_level"].value_counts().reindex(
        ["High", "Medium", "Low"], fill_value=0
    )

    fig1 = plot_risk_bar_chart(risk_counts)
    fig2 = plot_risk_donut_chart(risk_counts)
    fig3 = plot_anomaly_score_histogram(assessed)
    fig4 = plot_anomaly_scatter(assessed)
    assert fig1 is not None and fig2 is not None and fig3 is not None and fig4 is not None

    if issues:
        fig5 = plot_quality_issues_chart(pd.DataFrame(issues))
        assert fig5 is not None
