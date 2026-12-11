"""Enterprise Streamlit dashboard for the AI Risk & Data Quality Review Tool."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (  # noqa: E402
    DEFAULT_CONTAMINATION,
    get_anomaly_summary,
)
from src.explore_dataset import explore_dataset  # noqa: E402
from src.quality_checks import (  # noqa: E402
    DEFAULT_TRANSACTION_THRESHOLD,
    REQUIRED_COLUMNS,
)
from src.risk_assessment import (  # noqa: E402
    run_risk_pipeline,
    summarize_risk,
)

RISK_COLORS = {
    "High": "#DC2626",
    "Medium": "#D97706",
    "Low": "#16A34A",
}

RISK_ORDER = ["High", "Medium", "Low"]


def configure_page() -> None:
    """Configure Streamlit page metadata and inject enterprise styling."""
    st.set_page_config(
        page_title="AI Risk & Data Quality Review Platform",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
            }
            .hero-banner {
                background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #1D4ED8 100%);
                color: #F8FAFC;
                padding: 1.5rem 2rem;
                border-radius: 12px;
                margin-bottom: 1.25rem;
                border: 1px solid rgba(148, 163, 184, 0.2);
            }
            .hero-banner h1 {
                margin: 0;
                font-size: 1.85rem;
                font-weight: 700;
                color: #FFFFFF;
            }
            .hero-banner p {
                margin: 0.45rem 0 0 0;
                color: #CBD5E1;
                font-size: 0.98rem;
            }
            div[data-testid="stMetric"] {
                background-color: rgba(148, 163, 184, 0.08);
                border: 1px solid rgba(148, 163, 184, 0.25);
                padding: 0.85rem 1rem;
                border-radius: 10px;
            }
            .section-caption {
                color: #64748B;
                font-size: 0.9rem;
                margin-bottom: 0.75rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Display the top platform header banner."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI Risk &amp; Data Quality Review Platform</h1>
            <p>
                Enterprise customer data validation, Isolation Forest statistical anomaly detection,
                and priority-based risk assessment.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def load_input_dataset(uploaded_file) -> tuple[pd.DataFrame, str]:
    """Load either the uploaded CSV or the default customer dataset."""
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df, f"Uploaded file: {uploaded_file.name}"
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file is completely empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Malformed CSV format: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Unable to decode file. Please upload a UTF-8 encoded CSV."
            ) from exc
        except Exception as exc:
            raise ValueError(f"Unable to read uploaded file: {exc}") from exc

    default_path = PROJECT_ROOT / "data" / "customer_data.csv"
    if not default_path.exists():
        raise FileNotFoundError(
            f"Default customer dataset was not found at {default_path}."
        )
    return pd.read_csv(default_path), "Default dataset: data/customer_data.csv"


def build_sample_csv_bytes() -> bytes:
    """Create a small valid CSV template for user upload testing."""
    sample = pd.DataFrame(
        [
            {
                "customer_id": "C901",
                "name": "Aarav",
                "age": 34,
                "salary": 65000,
                "account_balance": 180000,
                "transaction_amount": 12500,
                "city": "Hyderabad",
                "account_type": "Savings",
                "email": "aarav@example.com",
            },
            {
                "customer_id": "C902",
                "name": "Diya",
                "age": 29,
                "salary": 72000,
                "account_balance": 240000,
                "transaction_amount": 185000,
                "city": "Bangalore",
                "account_type": "Current",
                "email": "diya@example.com",
            },
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


def plot_risk_bar_chart(risk_counts: pd.Series) -> plt.Figure:
    """Create a styled bar chart of customer counts by risk level."""
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [RISK_COLORS[level] for level in risk_counts.index]
    bars = ax.bar(risk_counts.index, risk_counts.values, color=colors, width=0.55)
    ax.set_title("Customers by Risk Level", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Customer Count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_val = max(risk_counts.values) if len(risk_counts) else 1
    ax.set_ylim(0, max(max_val * 1.18, 1))

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max(max_val * 0.02, 0.1),
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_risk_donut_chart(risk_counts: pd.Series) -> plt.Figure:
    """Create a donut chart showing percentage share across risk tiers."""
    fig, ax = plt.subplots(figsize=(6, 4))
    non_zero = risk_counts[risk_counts > 0]
    if non_zero.empty:
        ax.text(0.5, 0.5, "No records to display", ha="center", va="center")
        ax.axis("off")
        return fig

    colors = [RISK_COLORS[level] for level in non_zero.index]
    wedges, texts, autotexts = ax.pie(
        non_zero.values,
        labels=non_zero.index,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.78,
        wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(9)

    ax.set_title("Risk Tier Proportion", fontsize=12, fontweight="bold", pad=12)
    ax.axis("equal")
    fig.tight_layout()
    return fig


def plot_quality_issues_chart(issues_df: pd.DataFrame) -> plt.Figure:
    """Plot detected data quality issues grouped by issue type."""
    grouped = (
        issues_df.groupby("issue_type", as_index=False)["count"]
        .sum()
        .sort_values("count", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh(grouped["issue_type"], grouped["count"], color="#2563EB", height=0.55)
    ax.set_title("Detected Data Quality Issues by Type", fontsize=12, fontweight="bold")
    ax.set_xlabel("Affected Records / Occurrences")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.1,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(width)}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_anomaly_score_histogram(df: pd.DataFrame) -> plt.Figure:
    """Plot distribution of Isolation Forest decision scores."""
    fig, ax = plt.subplots(figsize=(6, 4))
    normal_scores = df.loc[df["anomaly_prediction"] == 1, "anomaly_score"]
    outlier_scores = df.loc[df["anomaly_prediction"] == -1, "anomaly_score"]

    if not normal_scores.empty:
        ax.hist(normal_scores, bins=18, alpha=0.75, color="#16A34A", label="Normal (1)")
    if not outlier_scores.empty:
        ax.hist(outlier_scores, bins=10, alpha=0.85, color="#DC2626", label="Outlier (-1)")

    ax.axvline(0.0, color="#0F172A", linestyle="--", linewidth=1.2, label="Decision Boundary (0)")
    ax.set_title("Isolation Forest Anomaly Score Distribution", fontsize=11, fontweight="bold")
    ax.set_xlabel("Anomaly Score (Lower = More Anomalous)")
    ax.set_ylabel("Customer Count")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_anomaly_scatter(df: pd.DataFrame) -> plt.Figure:
    """Plot account balance vs transaction amount colored by anomaly prediction."""
    fig, ax = plt.subplots(figsize=(6, 4))
    normal = df[df["anomaly_prediction"] == 1]
    outliers = df[df["anomaly_prediction"] == -1]

    if not normal.empty:
        ax.scatter(
            normal["account_balance"],
            normal["transaction_amount"],
            c="#2563EB",
            alpha=0.65,
            s=45,
            label="Normal (1)",
        )
    if not outliers.empty:
        ax.scatter(
            outliers["account_balance"],
            outliers["transaction_amount"],
            c="#DC2626",
            alpha=0.95,
            s=85,
            marker="X",
            label="Outlier (-1)",
        )

    ax.set_title("Account Balance vs. Transaction Amount", fontsize=11, fontweight="bold")
    ax.set_xlabel("Account Balance")
    ax.set_ylabel("Transaction Amount")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def render_kpis(summary: dict, total_issue_occurrences: int) -> None:
    """Render top-level executive KPI cards."""
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Customers", f"{summary['total_customers']:,}")
    col2.metric(
        "High Risk",
        f"{summary['high_risk']:,}",
        delta=f"{summary['high_pct']}% of total",
        delta_color="inverse",
    )
    col3.metric(
        "Medium Risk",
        f"{summary['medium_risk']:,}",
        delta=f"{summary['medium_pct']}% of total",
        delta_color="off",
    )
    col4.metric(
        "Low Risk",
        f"{summary['low_risk']:,}",
        delta=f"{summary['low_pct']}% of total",
        delta_color="normal",
    )
    col5.metric(
        "ML Anomalies",
        f"{summary['ml_anomalies']:,}",
        delta=f"{total_issue_occurrences} quality flags",
        delta_color="off",
    )


def render_overview_page(
    assessed_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    summary: dict,
) -> None:
    """Render Executive Overview page with KPIs, charts, and priority queue."""
    st.subheader("Executive Risk & Quality Summary")

    total_issue_occurrences = int(issues_df["count"].sum()) if not issues_df.empty else 0
    render_kpis(summary, total_issue_occurrences)

    st.info(
        "Risk Classification Policy: **High Risk** (Invalid Age, Invalid Salary, "
        "Unusual Transaction, or ML Outlier) strictly takes priority over **Medium Risk** "
        "(Missing Values, Duplicate Records, or Invalid Email). ML anomalies are statistical "
        "outliers for review — not confirmed fraud."
    )

    risk_counts = (
        assessed_df["risk_level"]
        .value_counts()
        .reindex(RISK_ORDER, fill_value=0)
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_bar = plot_risk_bar_chart(risk_counts)
        st.pyplot(fig_bar, width="stretch")
        plt.close(fig_bar)

    with chart_col2:
        fig_donut = plot_risk_donut_chart(risk_counts)
        st.pyplot(fig_donut, width="stretch")
        plt.close(fig_donut)

    st.divider()
    summary_col, action_col = st.columns([1.4, 1])

    with summary_col:
        st.subheader("Data Quality Issue Summary")
        if not issues_df.empty:
            st.dataframe(issues_df, width="stretch", hide_index=True)
        else:
            st.success("All rule-based data quality checks passed with zero issues.")

    with action_col:
        st.subheader("Export Full Risk Report")
        st.write(
            "Download the complete customer dataset enriched with anomaly predictions, "
            "anomaly scores, risk classifications, and detected risk reasons."
        )
        csv_bytes = assessed_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Risk Report (CSV)",
            data=csv_bytes,
            file_name="customer_risk_report.csv",
            mime="text/csv",
            width="stretch",
        )

    st.subheader("High-Risk Priority Review Queue")
    high_risk_df = assessed_df[assessed_df["risk_level"] == "High"].sort_values(
        by="anomaly_score", ascending=True
    )
    if high_risk_df.empty:
        st.success("No High-Risk customers detected in this dataset.")
    else:
        st.dataframe(
            high_risk_df[
                [
                    "customer_id",
                    "name",
                    "age",
                    "salary",
                    "transaction_amount",
                    "anomaly_prediction",
                    "anomaly_score",
                    "risk_level",
                    "risk_reasons",
                ]
            ],
            width="stretch",
            hide_index=True,
        )


def render_quality_page(raw_df: pd.DataFrame, issues_df: pd.DataFrame) -> None:
    """Render Data Quality Inspector page."""
    st.subheader("Rule-Based Data Quality Analysis")
    profile = explore_dataset(raw_df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows Inspected", f"{profile['shape'][0]:,}")
    m2.metric("Columns Inspected", f"{profile['shape'][1]:,}")
    m3.metric("Issue Groups", f"{len(issues_df):,}")
    m4.metric("Duplicate Rows", f"{profile['duplicate_count']:,}")

    if not issues_df.empty:
        col_left, col_right = st.columns([1.1, 1.2])
        with col_left:
            st.markdown("#### Detected Issues Breakdown")
            st.dataframe(issues_df, width="stretch", hide_index=True)
        with col_right:
            fig_issues = plot_quality_issues_chart(issues_df)
            st.pyplot(fig_issues, width="stretch")
            plt.close(fig_issues)
    else:
        st.success("No rule-based data quality issues detected in the active dataset.")

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Column Profiling & Missing Values")
        profile_df = pd.DataFrame(
            [
                {
                    "Column": col,
                    "Data Type": profile["dtypes"][col],
                    "Missing Count": profile["missing_values"][col],
                }
                for col in profile["columns"]
            ]
        )
        st.dataframe(profile_df, width="stretch", hide_index=True)

    with col_b:
        st.markdown("#### Validation Rules Reference")
        rules_df = pd.DataFrame(
            [
                {"Rule": "Missing Value", "Criteria": "Any null/empty value in required columns", "Risk": "Medium"},
                {"Rule": "Duplicate Records", "Criteria": "Exact duplicate customer rows", "Risk": "Medium"},
                {"Rule": "Invalid Email", "Criteria": "Non-null email failing standard format regex", "Risk": "Medium"},
                {"Rule": "Invalid Age", "Criteria": "Age < 18 or Age > 100", "Risk": "High"},
                {"Rule": "Invalid Salary", "Criteria": "Salary <= 0", "Risk": "High"},
                {"Rule": "Unusual Transaction", "Criteria": "Transaction < 0 or > configured threshold", "Risk": "High"},
            ]
        )
        st.dataframe(rules_df, width="stretch", hide_index=True)


def render_anomaly_page(assessed_df: pd.DataFrame) -> None:
    """Render ML Anomaly Detection page with charts and disclaimer."""
    st.subheader("Isolation Forest Statistical Anomaly Detection")
    st.warning(
        "Important Compliance Note: Isolation Forest flags records that deviate statistically "
        "from typical salary, account balance, and transaction patterns. An anomaly prediction "
        "(-1) does NOT confirm fraud — it prioritizes records for human review."
    )

    ml_summary = get_anomaly_summary(assessed_df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Records Scored", f"{ml_summary['total_records']:,}")
    k2.metric("Statistical Outliers (-1)", f"{ml_summary['anomaly_count']:,}")
    k3.metric("Normal Records (1)", f"{ml_summary['normal_count']:,}")
    k4.metric("Outlier Rate", f"{ml_summary['anomaly_rate_pct']}%")

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = plot_anomaly_score_histogram(assessed_df)
        st.pyplot(fig_hist, width="stretch")
        plt.close(fig_hist)
    with c2:
        fig_scatter = plot_anomaly_scatter(assessed_df)
        st.pyplot(fig_scatter, width="stretch")
        plt.close(fig_scatter)

    st.divider()
    st.markdown("#### Flagged Statistical Outliers")
    anomalies_df = assessed_df[assessed_df["anomaly_prediction"] == -1].sort_values(
        by="anomaly_score", ascending=True
    )

    if anomalies_df.empty:
        st.success("No statistical anomalies detected under the current contamination setting.")
    else:
        st.dataframe(
            anomalies_df[
                [
                    "customer_id",
                    "name",
                    "salary",
                    "account_balance",
                    "transaction_amount",
                    "anomaly_score",
                    "risk_level",
                    "risk_reasons",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            label="Download Flagged Anomalies (CSV)",
            data=anomalies_df.to_csv(index=False).encode("utf-8"),
            file_name="ml_anomalies_report.csv",
            mime="text/csv",
        )


def render_explorer_page(assessed_df: pd.DataFrame) -> None:
    """Render searchable and filterable Customer Risk Assessment Explorer."""
    st.subheader("Customer Risk Assessment Explorer")

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns([1.6, 1.1, 1.1, 1.1])

    with filter_col1:
        search_query = st.text_input(
            "Search customers",
            placeholder="Search ID, name, email, city, or risk reason...",
        ).strip()

    with filter_col2:
        selected_risks = st.multiselect(
            "Risk Level",
            options=RISK_ORDER,
            default=RISK_ORDER,
        )

    with filter_col3:
        anomaly_filter = st.selectbox(
            "ML Anomaly Status",
            options=["All Records", "ML Outliers Only (-1)", "Normal Only (1)"],
        )

    with filter_col4:
        cities = sorted(assessed_df["city"].dropna().astype(str).unique().tolist())
        selected_cities = st.multiselect(
            "City",
            options=cities,
            default=cities,
        )

    account_types = sorted(
        assessed_df["account_type"].dropna().astype(str).unique().tolist()
    )
    selected_accounts = st.multiselect(
        "Account Type",
        options=account_types,
        default=account_types,
    )

    filtered = assessed_df.copy()

    if selected_risks:
        filtered = filtered[filtered["risk_level"].isin(selected_risks)]
    else:
        filtered = filtered.iloc[0:0]

    if anomaly_filter == "ML Outliers Only (-1)":
        filtered = filtered[filtered["anomaly_prediction"] == -1]
    elif anomaly_filter == "Normal Only (1)":
        filtered = filtered[filtered["anomaly_prediction"] == 1]

    if selected_cities:
        filtered = filtered[filtered["city"].astype(str).isin(selected_cities)]
    else:
        filtered = filtered.iloc[0:0]

    if selected_accounts:
        filtered = filtered[filtered["account_type"].astype(str).isin(selected_accounts)]
    else:
        filtered = filtered.iloc[0:0]

    if search_query:
        query_lower = search_query.lower()
        search_columns = ["customer_id", "name", "email", "city", "risk_reasons"]
        match_mask = pd.Series(False, index=filtered.index)
        for col in search_columns:
            if col in filtered.columns:
                match_mask = match_mask | (
                    filtered[col].astype(str).str.lower().str.contains(query_lower, na=False)
                )
        filtered = filtered[match_mask]

    st.caption(f"Showing **{len(filtered)}** of **{len(assessed_df)}** total customer records.")

    display_columns = [
        "customer_id",
        "name",
        "age",
        "salary",
        "account_balance",
        "transaction_amount",
        "city",
        "account_type",
        "email",
        "anomaly_prediction",
        "anomaly_score",
        "risk_level",
        "risk_reasons",
    ]

    st.dataframe(
        filtered[display_columns],
        width="stretch",
        hide_index=True,
        column_config={
            "anomaly_score": st.column_config.NumberColumn(
                "anomaly_score", format="%.4f"
            ),
            "salary": st.column_config.NumberColumn("salary", format="%.0f"),
            "account_balance": st.column_config.NumberColumn(
                "account_balance", format="%.0f"
            ),
            "transaction_amount": st.column_config.NumberColumn(
                "transaction_amount", format="%.0f"
            ),
        },
    )

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download Filtered Customer Report (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_customer_risk_report.csv",
            mime="text/csv",
            width="stretch",
            disabled=filtered.empty,
        )
    with dl_col2:
        st.download_button(
            label="Download Complete Risk Report (CSV)",
            data=assessed_df.to_csv(index=False).encode("utf-8"),
            file_name="customer_risk_report.csv",
            mime="text/csv",
            width="stretch",
        )


def main() -> None:
    """Run the Streamlit dashboard application."""
    configure_page()
    render_header()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Workspace",
        options=[
            "Overview & KPIs",
            "Data Quality Summary",
            "ML Anomaly Detection",
            "Customer Risk Explorer",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Dataset Source")
    uploaded_file = st.sidebar.file_uploader(
        "Upload Customer CSV",
        type=["csv"],
        help="Required columns: " + ", ".join(REQUIRED_COLUMNS),
    )

    st.sidebar.download_button(
        label="Download Sample CSV Template",
        data=build_sample_csv_bytes(),
        file_name="sample_customer_template.csv",
        mime="text/csv",
        width="stretch",
    )

    with st.sidebar.expander("Model & Rule Settings", expanded=False):
        contamination = st.slider(
            "Isolation Forest Contamination",
            min_value=0.01,
            max_value=0.25,
            value=DEFAULT_CONTAMINATION,
            step=0.01,
            help="Expected proportion of statistical outliers in the dataset.",
        )
        tx_threshold = st.number_input(
            "High Transaction Threshold",
            min_value=1000.0,
            max_value=10000000.0,
            value=float(DEFAULT_TRANSACTION_THRESHOLD),
            step=5000.0,
            help="Transactions above this threshold are flagged as High risk.",
        )

    try:
        raw_df, source_label = load_input_dataset(uploaded_file)
    except (ValueError, FileNotFoundError) as exc:
        st.error(f"Dataset Load Error: {exc}")
        st.stop()

    if uploaded_file is not None:
        st.sidebar.success(f"Loaded: {uploaded_file.name} ({len(raw_df)} rows)")
    else:
        st.sidebar.info(f"Active: Default Dataset ({len(raw_df)} rows)")

    try:
        assessed_df, quality_issues = run_risk_pipeline(
            raw_df,
            contamination=contamination,
            transaction_threshold=tx_threshold,
            random_state=42,
        )
    except ValueError as exc:
        st.error(f"Validation / Processing Error: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected error during risk assessment: {exc}")
        st.stop()

    issues_df = pd.DataFrame(quality_issues) if quality_issues else pd.DataFrame()
    summary = summarize_risk(assessed_df)

    st.success(
        f"Risk assessment completed for **{summary['total_customers']}** records "
        f"({source_label})."
    )

    if page == "Overview & KPIs":
        render_overview_page(assessed_df, issues_df, summary)
    elif page == "Data Quality Summary":
        render_quality_page(raw_df, issues_df)
    elif page == "ML Anomaly Detection":
        render_anomaly_page(assessed_df)
    else:
        render_explorer_page(assessed_df)


if __name__ == "__main__":
    main()
