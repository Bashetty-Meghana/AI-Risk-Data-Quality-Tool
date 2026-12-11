# AI Risk & Data Quality Review Tool

An enterprise-style Python, Machine Learning, and Streamlit platform for automated **customer data quality validation**, **statistical anomaly detection (Isolation Forest)**, and **priority-based risk classification**.

---

## 1. Project Overview

Financial and customer-facing organizations rely on accurate customer records to drive onboarding, compliance reviews, and transaction monitoring. Poor-quality records (missing fields, duplicates, invalid demographics, malformed emails) and unusual behavioral patterns (extreme transaction amounts or outlier financial profiles) create operational and risk-management blind spots.

The **AI Risk & Data Quality Review Tool** combines deterministic **rule-based data quality checks** with unsupervised **Machine Learning anomaly detection (Scikit-learn Isolation Forest)** to evaluate customer datasets, classify records into **High**, **Medium**, and **Low** risk tiers, and present actionable insights in an interactive **Streamlit** dashboard.

> **Important Note:** Machine Learning anomalies detected by Isolation Forest represent **statistical outliers** prioritized for analyst review—they are **not** treated as confirmed fraud.

---

## 2. Problem Statement

Manual spreadsheet inspections do not scale and often miss subtle multi-dimensional outliers (for example, an unusual combination of salary, account balance, and transaction amount). At the same time, pure ML models cannot catch schema or domain-validity defects such as negative ages, malformed email addresses, or duplicate rows.

Organizations need a unified workflow that:
1. Validates explicit business and data quality rules.
2. Surfaces multi-feature statistical outliers without requiring labeled fraud data.
3. Combines both signals under a clear, deterministic risk priority hierarchy.
4. Gives analysts a searchable, filterable dashboard with exportable reports.

---

## 3. Project Objectives

- Automate detection of missing values, exact duplicate rows, invalid ages, invalid salaries, malformed emails, and unusual transaction amounts.
- Detect multi-dimensional numerical outliers using **Isolation Forest** (`salary`, `account_balance`, `transaction_amount`).
- Assign deterministic customer risk tiers (**High**, **Medium**, **Low**) where **High risk strictly overrides Medium risk**, accompanied by human-readable `risk_reasons`.
- Provide a clean, modular Python backend separated from CLI entrypoints and covered by automated **pytest** unit and integration tests.
- Deliver an interactive **Streamlit** dashboard supporting custom CSV uploads, schema validation, visual analytics, search/filtering, and CSV report downloads.

---

## 4. Features

- **Synthetic Dataset Generator (`src/generate_dataset.py`)**: Creates realistic customer records with configurable size, seed, and injected data quality anomalies.
- **Exploratory Data Profiling (`src/explore_dataset.py`)**: Summarizes dataset dimensions, data types, missing counts, duplicates, and descriptive statistics.
- **Rule-Based Data Quality Engine (`src/quality_checks.py`)**:
  - Schema & non-empty validation (`validate_dataframe`)
  - Missing value detection across columns
  - Exact duplicate row detection
  - Invalid age detection (`< 18` or `> 100`)
  - Invalid salary detection (`<= 0`)
  - Invalid email format detection (regex-based on non-null emails)
  - Unusual transaction detection (`< 0` or `> 100,000`, configurable)
- **ML Anomaly Detection (`src/anomaly_detection.py`)**:
  - Median imputation for missing numerical features
  - Scikit-learn `IsolationForest` producing `anomaly_prediction` (`1` normal, `-1` outlier) and continuous `anomaly_score`
- **Priority-Based Risk Assessment (`src/risk_assessment.py`)**:
  - Combines rule-based masks and ML predictions using vectorized `numpy.select`
  - Guarantees High risk overrides Medium risk
  - Generates per-customer `risk_reasons` and exports CSV reports
- **Enterprise Streamlit Dashboard (`dashboard/app.py`)**:
  - Sidebar navigation across 4 workspaces (`Overview & KPIs`, `Data Quality Summary`, `ML Anomaly Detection`, `Customer Risk Explorer`)
  - Executive KPI cards (Total Customers, High/Medium/Low Risk counts & percentages, ML Anomalies)
  - Risk distribution bar & donut charts, quality issue breakdown chart, anomaly score histogram, and balance vs. transaction scatter plot
  - CSV upload with strict error handling + downloadable sample CSV template
  - Search by ID, name, email, city, or risk reason; multi-select filtering by risk level, ML anomaly status, city, and account type
  - Full, filtered, and anomaly-only CSV report downloads

---

## 5. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.13 | Core backend, ML pipeline, and UI |
| Data Processing | Pandas, NumPy | Vectorized validation, imputation, and risk masking |
| Machine Learning | Scikit-learn (`IsolationForest`) | Unsupervised statistical anomaly detection |
| Dashboard UI | Streamlit | Interactive multi-view web application |
| Visualization | Matplotlib | Styled bar, donut, histogram, and scatter charts |
| Testing | Pytest | Automated unit and integration test suite |

---

## 6. System Architecture

```text
+-------------------------------------------------------------------+
|                     Streamlit Dashboard (dashboard/app.py)        |
|  [Sidebar Upload & Settings] -> [4 Interactive Review Workspaces] |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                Risk Pipeline (src/risk_assessment.py)             |
|   run_risk_pipeline() -> classify_risk() -> summarize_risk()      |
+-----------------+-------------------------------+-----------------+
                  |                               |
                  v                               v
+---------------------------------+   +-----------------------------+
|  Data Quality Engine            |   |  ML Anomaly Engine          |
|  (src/quality_checks.py)        |   |  (src/anomaly_detection.py) |
|  - Schema & type validation     |   |  - Median imputation        |
|  - Missing, duplicates, email   |   |  - IsolationForest model    |
|  - Age, salary, transactions    |   |  - Predictions & scores     |
+---------------------------------+   +-----------------------------+
                  |                               |
                  +---------------+---------------+
                                  v
            +-------------------------------------------+
            |  Data & Reports (data/ & reports/)        |
            |  - data/customer_data.csv                 |
            |  - reports/customer_risk_report.csv       |
            +-------------------------------------------+
```

### Project Structure

```text
AI-Risk-Data-Quality-Tool/
├── dashboard/
│   └── app.py                     # Enterprise Streamlit dashboard
├── data/
│   └── customer_data.csv          # Default synthetic customer dataset (100 rows)
├── reports/
│   └── customer_risk_report.csv   # Generated risk assessment CSV output
├── screenshots/                   # Dashboard screenshots embedded in README
├── src/
│   ├── __init__.py
│   ├── anomaly_detection.py       # Isolation Forest preprocessing & scoring
│   ├── check_data_issues.py       # Row-level CLI data quality inspector
│   ├── explore_dataset.py         # Dataset profiling & summary statistics
│   ├── generate_dataset.py        # Synthetic customer dataset generator
│   ├── quality_checks.py          # Reusable rule-based validation checks
│   └── risk_assessment.py         # End-to-end risk pipeline & priority classifier
├── tests/
│   ├── conftest.py                # Shared small temporary DataFrame fixtures
│   ├── test_anomaly_detection.py  # Isolation Forest & imputation tests
│   ├── test_dashboard_helpers.py  # CSV upload validation & chart smoke tests
│   ├── test_quality_checks.py     # Rule-based validation unit tests
│   └── test_risk_assessment.py    # Risk priority & pipeline integration tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 7. Project Workflow

1. **Ingest & Validate**: Load the default CSV (`data/customer_data.csv`) or a user-uploaded CSV, verify all 9 required columns exist, verify the dataset is non-empty, and coerce numerical columns (`age`, `salary`, `account_balance`, `transaction_amount`).
2. **Data Quality Evaluation**: Run `run_all_checks(df)` to aggregate column-level missing values, duplicates, invalid ages/salaries/emails, and unusual transactions.
3. **ML Feature Preparation & Scoring**: Extract `salary`, `account_balance`, and `transaction_amount`, impute missing numerical values with column medians, and fit `IsolationForest(n_estimators=100, contamination=0.05, random_state=42)` to compute `anomaly_prediction` and `anomaly_score`.
4. **Priority Risk Classification**: Apply `classify_risk(df)` using `np.select` so High-risk criteria strictly override Medium-risk criteria, generating `risk_level` and `risk_reasons`.
5. **Review & Export**: Inspect KPIs, charts, and filtered customer records in Streamlit or export `reports/customer_risk_report.csv`.

---

## 8. Data Quality Validation Methodology

| Check | Rule / Condition | Assigned Risk |
| :--- | :--- | :--- |
| **Missing Value** | Any `NaN`/`None` in required columns | Medium |
| **Duplicate Records** | Exact duplicate rows across source columns | Medium |
| **Invalid Email** | Non-null email not matching `^[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}$` | Medium |
| **Invalid Age** | `age < 18` or `age > 100` | High |
| **Invalid Salary** | `salary <= 0` | High |
| **Unusual Transaction** | `transaction_amount < 0` or `transaction_amount > 100000` (configurable) | High |

> **Design Note:** Missing emails are reported under **Missing Value** rather than double-counted under **Invalid Email**.

---

## 9. Isolation Forest Explanation

**Isolation Forest** is an unsupervised tree-based anomaly detection algorithm that isolates observations by randomly selecting a feature and a split value between its minimum and maximum values:

- **Why it works:** Anomalous records lie far from dense clusters and require **shorter average path lengths** in random decision trees to be isolated from normal points.
- **Inputs used:** `salary`, `account_balance`, and `transaction_amount` (after median imputation for missing values).
- **Outputs:**
  - `anomaly_prediction`: `-1` for statistical outliers, `1` for normal observations.
  - `anomaly_score`: Continuous `decision_function` score where lower/negative values indicate stronger anomaly signals.
- **Disclaimer:** Predictions highlight statistical deviations for human review and **never** represent confirmed fraud on their own.

---

## 10. Risk Classification Methodology

Each customer record is evaluated independently across all High-risk and Medium-risk boolean masks and classified using deterministic priority logic:

1. **High Risk** (strictly highest priority): Triggered if a record has **any** of:
   - Invalid Age (`< 18` or `> 100`)
   - Invalid Salary (`<= 0`)
   - Unusual Transaction (`< 0` or `> threshold`)
   - ML Statistical Anomaly (`anomaly_prediction == -1`)
2. **Medium Risk** (only when no High-risk trigger is active): Triggered if a record has **any** of:
   - Missing Value in core columns
   - Exact Duplicate Record
   - Invalid Email Format
3. **Low Risk**: Assigned when neither High nor Medium triggers apply.

---

## 11. Installation Steps

```bash
# 1. Clone the repository
git clone <your-github-repo-url>
cd AI-Risk-Data-Quality-Tool

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 12. Execution Commands

### Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

### Run Backend CLI Modules Directly

```bash
# Explore dataset structure and summary stats
python src/explore_dataset.py

# Inspect row-level data quality issues
python src/check_data_issues.py

# Run Isolation Forest anomaly detection report
python src/anomaly_detection.py

# Run end-to-end risk pipeline and save reports/customer_risk_report.csv
python src/risk_assessment.py

# (Optional) Regenerate synthetic dataset in data/customer_data.csv
python src/generate_dataset.py
```

---

## 13. Testing Instructions

Run the complete automated test suite using Pytest:

```bash
python -m pytest -v
```

Test coverage includes:
- `tests/test_quality_checks.py`: Missing values, duplicates, age/salary/email/transaction rules, schema validation.
- `tests/test_anomaly_detection.py`: Isolation Forest output structure, deterministic outlier detection, median imputation, all-null failure handling.
- `tests/test_risk_assessment.py`: High/Medium/Low classification, High-over-Medium priority enforcement, edge cases, and pipeline summary.
- `tests/test_dashboard_helpers.py`: Sample CSV template, invalid/empty CSV error handling, and chart rendering.

---

## 14. Dashboard Workspaces

Run `streamlit run dashboard/app.py` to explore the 4 interactive workspaces:

1. **Overview & KPIs**: Executive KPI cards (Total Customers, High/Medium/Low Risk counts & shares, ML Anomalies), Risk Tier bar & donut charts, Data Quality summary table, High-Risk Priority Review Queue, and Full CSV Report download.
2. **Data Quality Summary**: Issue counts by category, horizontal issue breakdown chart, column-level missing-value & data-type profiling, and validation rule reference table.
3. **ML Anomaly Detection**: Statistical outlier KPIs, Isolation Forest score distribution histogram, Account Balance vs. Transaction Amount scatter plot, compliance disclaimer, and anomaly-only CSV export.
4. **Customer Risk Explorer**: Real-time search across ID/name/email/city/risk reasons, multi-filters (Risk Level, ML Anomaly status, City, Account Type), formatted customer table, and filtered/complete CSV downloads.

---

## Application Screenshots

All screenshots below are captured directly from the live running Streamlit application using the default 100-record dataset (`data/customer_data.csv`).

### 1. Main Dashboard & Executive KPIs
Displays sidebar navigation, CSV upload controls, total customer KPI (`100`), High/Medium/Low risk counts (`6`, `5`, `89`), ML anomaly count (`5`), and the risk classification policy banner.

![Main Dashboard](screenshots/dashboard.png)

### 2. Risk Distribution & Summary Export
Shows the side-by-side customer count bar chart and percentage donut chart across risk tiers alongside the Data Quality Issue Summary table, full CSV report download button, and High-Risk Priority Review Queue.

![Risk Distribution](screenshots/risk_distribution.png)

### 3. Data Quality Analysis
Details rule-based validation metrics (`100` rows, `9` columns, `7` issue groups, `1` duplicate row), detected issue breakdown table and horizontal bar chart, column-level profiling, and validation rules reference.

![Data Quality Analysis](screenshots/data_quality_analysis.png)

### 4. ML Anomaly Detection (Isolation Forest)
Presents the statistical anomaly compliance notice, ML summary KPIs (`5` outliers at `5.0%`), Isolation Forest anomaly score distribution histogram, Account Balance vs. Transaction Amount scatter plot, and the flagged statistical outliers table.

![Anomaly Detection](screenshots/anomaly_detection.png)

### 5. Customer Risk Assessment Explorer
Provides real-time text search and multi-select filtering by Risk Level, ML Anomaly Status, City, and Account Type over the assessed customer dataset.

![Customer Risk Report](screenshots/customer_risk_report.png)

### 6. CSV Upload & Report Download
Demonstrates sidebar custom CSV upload, sample CSV template download, and bottom export buttons for downloading either the filtered customer view or the complete risk assessment report.

![CSV Upload and Report Download](screenshots/report_download.png)

---

## 15. Sample Output

Running `python src/risk_assessment.py` on the default 100-record dataset (`data/customer_data.csv`) produces:

```text
Customer Risk Assessment Pipeline Complete
Total Customers : 100
High Risk       : 6 (6.0%)
Medium Risk     : 5 (5.0%)
Low Risk        : 89 (89.0%)
ML Anomalies    : 5 (statistical outliers for review)
Quality Issues  : 7 issue groups detected
Saved Report    : reports/customer_risk_report.csv
```

Sample rows from `reports/customer_risk_report.csv`:

| customer_id | name | age | salary | transaction_amount | anomaly_prediction | anomaly_score | risk_level | risk_reasons |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| C001 | Ravi | 57.0 | 96923.0 | 14325 | 1 | 0.0135 | Low | No Issues |
| C006 | Ravi | NaN | 43748.0 | 39579 | 1 | 0.0965 | Medium | Missing Value |
| C031 | Kiran | -5.0 | 78781.0 | 49274 | 1 | 0.0512 | High | Invalid Age |
| C041 | Arjun | 61.0 | -1000.0 | 36215 | -1 | -0.0904 | High | Invalid Salary; ML Anomaly (Review Recommended) |
| C051 | Pooja | 41.0 | 30138.0 | 575 | 1 | 0.0195 | Medium | Invalid Email |
| C061 | Anjali | 22.0 | 74088.0 | 900000 | -1 | -0.2489 | High | Unusual Transaction; ML Anomaly (Review Recommended) |

---

## 16. Future Enhancements

- **Database Persistence (MySQL / SQLAlchemy)**: Store historical customer assessments and audit trails in a relational database.
- **GenAI Risk Explanations**: Integrate an LLM layer to summarize customer risk profiles and draft analyst review notes in natural language.
- **Model Persistence & Drift Monitoring**: Save trained models with `joblib`, support train/inference splits, and track score drift over time.
- **Feature Scaling & Multi-Model Ensembles**: Compare Isolation Forest with Local Outlier Factor (LOF) or One-Class SVM for broader anomaly benchmarking.
- **Automated Batch Scheduling & Alerts**: Schedule daily CSV/database ingestion jobs with email or Slack alerts for High-risk surges.
