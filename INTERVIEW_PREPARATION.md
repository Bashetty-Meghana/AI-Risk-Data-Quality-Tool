# Interview Preparation Guide — AI Risk & Data Quality Review Tool

This guide prepares you to explain the **AI Risk & Data Quality Review Tool** clearly, accurately, and confidently in **Python, Data Analyst, AI/ML, and GenAI** interviews—strictly grounded in the actual implemented codebase.

---

## 1. Project Explanation in Simple English

> "I built an end-to-end **AI Risk & Data Quality Review Tool** in Python. It takes customer financial datasets (either the default dataset or any uploaded CSV), validates data quality using explicit business rules (such as missing values, duplicates, invalid age/salary/email, and unusual transactions), and runs an unsupervised Machine Learning model (**Isolation Forest**) on numerical features (`salary`, `account_balance`, and `transaction_amount`) to spot statistical outliers. It then combines both rule-based and ML signals into **High**, **Medium**, and **Low** risk levels—where High risk always takes priority over Medium risk—and displays KPIs, charts, searchable tables, and downloadable reports in an interactive **Streamlit** dashboard."

---

## 2. Problem This Project Solves

In real-world banking, fintech, and analytics pipelines, bad data and unusual customer behavior cause failed downstream models, compliance errors, and manual review bottlenecks:
- **Pure rule engines** catch known errors (like negative salary or invalid email) but miss unusual combinations across multiple numerical features.
- **Pure ML models** catch multi-dimensional statistical outliers without labeled fraud data, but they do not enforce schema rules like email format or duplicate detection.
- This tool solves both problems in one unified pipeline and explains *why* each customer was flagged (`risk_reasons`).

---

## 3. Why Python and Pandas Were Used

- **Python** is the industry standard for data engineering, machine learning, and rapid web prototyping (`scikit-learn`, `pandas`, `streamlit`, `pytest`).
- **Pandas** provides fast, vectorized operations on tabular CSV data (`pd.to_numeric`, `isnull()`, `duplicated()`, boolean masking, `.str.match()`, median imputation) without slow Python `for`-loops over rows.
- **NumPy** (`np.select`) allows clean, deterministic priority-based risk classification across thousands of rows in a single vectorized step.

---

## 4. Why Isolation Forest Was Selected

1. **No labeled fraud dataset required (Unsupervised):** In many real data quality and risk review tasks, you do not have historical ground-truth fraud labels (`0`/`1`). Isolation Forest learns normal vs. outlier behavior directly from unlabeled data.
2. **Works well on multi-dimensional tabular data:** It simultaneously evaluates `salary`, `account_balance`, and `transaction_amount`.
3. **Fast & scalable:** Time complexity is roughly linear in sample size (`O(n log psi)` during tree building with subsampling, fast scoring).
4. **Interpretable scores:** `decision_function()` outputs continuous anomaly scores so analysts can rank the most extreme outliers first.

---

## 5. How Anomaly Detection Works in This Project

1. Extract the 3 numerical features: `salary`, `account_balance`, `transaction_amount`.
2. Coerce values to numeric (`pd.to_numeric(..., errors="coerce")`) and verify no feature column is completely empty.
3. Impute missing numerical values using each column's **median** (robust to extreme outliers compared to the mean).
4. Fit `IsolationForest(n_estimators=100, contamination=0.05, random_state=42)`:
   - Each tree recursively picks a random feature and a random split value between min and max.
   - Outliers are far from the main cluster, so they get isolated near the root of the trees (short average path length).
5. Generate:
   - `anomaly_prediction`: `-1` (statistical outlier) or `1` (normal).
   - `anomaly_score`: continuous score from `decision_function` (lower/negative = more anomalous).
6. **Important distinction:** Predictions of `-1` flag statistical outliers for human review—**not** confirmed fraud.

---

## 6. Rule-Based Validation vs. ML-Based Anomaly Detection

| Aspect | Rule-Based Validation (`src/quality_checks.py`) | ML Anomaly Detection (`src/anomaly_detection.py`) |
| :--- | :--- | :--- |
| **Logic** | Explicit deterministic thresholds & regex | Unsupervised statistical Isolation Forest |
| **What it catches** | Missing values, duplicates, age `< 18` or `> 100`, salary `<= 0`, bad emails, transactions `< 0` or `> 100,000` | Multi-feature combinations that deviate from the overall population distribution |
| **Requires training data?** | No | Fits on the dataset's numerical distribution |
| **Explainability** | 100% explicit rule name (e.g., `Invalid Age`) | Relative `anomaly_score` + feature inspection |
| **Role in this tool** | Enforces data hygiene & hard domain boundaries | Surfaces hidden statistical outliers for review |

---

## 7. How Risk Levels Are Assigned

Risk classification is implemented in `classify_risk()` (`src/risk_assessment.py`) using vectorized boolean masks and `np.select([high_mask, medium_mask], ["High", "Medium"], default="Low")`:

- **High Risk (Highest Priority):**
  - `age < 18` or `age > 100`
  - `salary <= 0`
  - `transaction_amount < 0` or `transaction_amount > threshold` (default `100,000`)
  - `anomaly_prediction == -1` (ML statistical outlier)
- **Medium Risk (Applied only if no High-risk condition is triggered):**
  - Any missing value in required source columns
  - Exact duplicate record (`duplicated(keep=False)`)
  - Non-null malformed email failing regex validation
- **Low Risk:**
  - No rule-based or ML issues detected.

Every row also receives a `risk_reasons` string (e.g., `"Invalid Salary; ML Anomaly (Review Recommended)"` or `"No Issues"`).

---

## 8. How Missing Values Are Handled

Missing values are handled cleanly in two places:
1. **Quality Reporting & Medium Risk:** `check_missing_values(df)` counts `NaN`/`None` per column, and `classify_risk(df)` marks any row with missing core values as **Medium** risk (unless overridden by a High-risk issue). Missing emails are flagged as `Missing Value` rather than double-counted as `Invalid Email`.
2. **ML Preprocessing (`prepare_anomaly_features`):** Scikit-learn's `IsolationForest` cannot process `NaN` values directly, so missing numerical values in `salary`, `account_balance`, and `transaction_amount` are imputed with the **column median** (not mean, so a `900,000` transaction outlier doesn't skew imputation). If an entire numerical column is `NaN`, a clear `ValueError` is raised.

---

## 9. How the Dashboard Works

The Streamlit app (`dashboard/app.py`) acts purely as a presentation and interaction layer on top of the modular `src/` pipeline:
1. **Sidebar Controls:** Users navigate across 4 workspaces (`Overview & KPIs`, `Data Quality Summary`, `ML Anomaly Detection`, `Customer Risk Explorer`), upload a custom CSV (or use the default `data/customer_data.csv`), download a sample CSV template, and adjust `contamination` or `transaction_threshold`.
2. **Validation Guardrails:** `load_input_dataset()` and `validate_dataframe()` catch empty files, malformed CSVs, non-UTF-8 encodings, missing required columns, and all-null numerical columns—showing clear `st.error()` messages and stopping safely.
3. **Analytics & Export:** Displays executive KPI cards, Matplotlib bar/donut/histogram/scatter charts, real-time search and multi-filters, and downloadable CSV reports (full, filtered, or anomalies-only).

---

## 10. Project Architecture

- **Separation of Concerns:**
  - `src/quality_checks.py`: Validation rules & masks (zero UI or file I/O side effects).
  - `src/anomaly_detection.py`: Feature preparation, Isolation Forest training/scoring, and summary stats.
  - `src/risk_assessment.py`: Combines rule checks + ML predictions with strict High > Medium priority.
  - `src/explore_dataset.py`, `src/check_data_issues.py`, `src/generate_dataset.py`: Reusable helpers with `if __name__ == "__main__":` CLI entrypoints.
  - `dashboard/app.py`: Streamlit UI calling `run_risk_pipeline()` without duplicating backend logic.
  - `tests/`: Pytest suite using isolated temporary DataFrames (`conftest.py`) so `data/customer_data.csv` is never modified during testing.

---

## 11. Challenges Faced and Solutions

1. **Risk Priority Overwrite Bug:**
   - *Challenge:* Looping sequentially over quality issues originally caused a Medium-risk rule (`Invalid Email`) evaluated later to overwrite an earlier High-risk classification (`Invalid Age`).
   - *Solution:* Replaced sequential overwriting with independent boolean masks and `np.select([high_mask, medium_mask], ["High", "Medium"], default="Low")` so High risk always takes priority.
2. **Missing Emails Double-Counted as Invalid Emails:**
   - *Challenge:* Running `~df["email"].str.match(..., na=False)` flagged `NaN` emails as both `Missing Value` and `Invalid Email`, and crashed if an entire column was `NaN`.
   - *Solution:* Cast to `"string"` dtype and checked `non_null_mask & ~matches_pattern` so missing emails are reported once under Missing Value.
3. **Import-Time Script Execution & Duplicated Logic:**
   - *Challenge:* Original scripts executed `pd.read_csv()` and `IsolationForest` immediately on import, blocking unit testing, and duplicated ML/risk logic between `src/` and `dashboard/app.py`.
   - *Solution:* Wrapped all CLI code under `if __name__ == "__main__":`, centralized business logic in `src/`, and made `dashboard/app.py` call `run_risk_pipeline()`.
4. **Derived Columns Affecting Duplicate/Missing Checks:**
   - *Challenge:* Adding `anomaly_prediction` or `risk_level` before rule checks could interfere with column-level checks.
   - *Solution:* Run quality checks on clean source columns and exclude `DERIVED_COLUMNS` inside `classify_risk()`.

---

## 12. Limitations

1. **Synthetic Dataset:** The default `data/customer_data.csv` (100 rows) is synthetically generated rather than real production banking data.
2. **Unsupervised ML Without Ground Truth:** Because there are no true fraud labels, model accuracy/F1 cannot be measured directly—ML flags must be treated as review leads, not confirmed fraud.
3. **Contamination Assumption:** `IsolationForest(contamination=0.05)` assumes roughly 5% of records are outliers, which can produce false positives on completely clean datasets unless tuned.
4. **CSV-Only Persistence:** Currently reads/writes CSV files in memory and `reports/`; no live database backend (e.g., MySQL/PostgreSQL) is wired yet.
5. **In-Sample Scoring:** The model currently fits and predicts on the uploaded batch rather than loading a pre-trained baseline model.

---

## 13. Possible Future Improvements

- Persist historical assessments and audit logs to **MySQL / PostgreSQL via SQLAlchemy**.
- Add a **GenAI / LLM Copilot** summary panel to explain High-risk customer profiles and suggest remediation steps in plain English.
- Support pre-trained model persistence (`joblib`) and **train vs. inference** separation for production drift monitoring.
- Add **unit-level data lineage & column-mapping UI** so arbitrary CSV schemas can be mapped interactively.
- Add **automated batch scheduling** and alert notifications when High-risk counts exceed thresholds.

---

## 14. Technical Interview Questions & Answers (28 Q&As)

### Python & Software Engineering

**Q1. Why did you refactor scripts to use `if __name__ == "__main__":`?**
> **A:** Without `if __name__ == "__main__":`, importing a module in Pytest or Streamlit immediately executes file reads, model training, and print statements. Separating reusable functions from CLI entrypoints makes the code testable, import-safe, and modular.

**Q2. How did you avoid hardcoded absolute paths in your Python modules?**
> **A:** I used `pathlib.Path(__file__).resolve().parent.parent` to compute the project root dynamically relative to the module location, so CLI scripts and the dashboard work regardless of the current working directory.

**Q3. How do you prevent functions from accidentally mutating the caller's DataFrame?**
> **A:** Functions like `validate_dataframe()`, `detect_anomalies()`, and `classify_risk()` call `df.copy()` before coercing types or adding derived columns (`anomaly_prediction`, `anomaly_score`, `risk_level`, `risk_reasons`), ensuring the original DataFrame stays untouched.

**Q4. How do you handle invalid or malformed CSV uploads in the Streamlit app?**
> **A:** `load_input_dataset()` catches `pd.errors.EmptyDataError`, `pd.errors.ParserError`, and `UnicodeDecodeError`, raising clear `ValueError` messages. Then `validate_dataframe()` checks that the DataFrame is non-empty and contains all 9 required columns before running the pipeline.

**Q5. Why did you centralize regex and threshold constants in `src/quality_checks.py`?**
> **A:** Centralizing `EMAIL_REGEX`, `MIN_VALID_AGE`, `MAX_VALID_AGE`, `DEFAULT_TRANSACTION_THRESHOLD`, and mask helper functions (`get_invalid_email_mask`, etc.) guarantees that data quality summaries, CLI inspection scripts, risk classification, and the dashboard always apply the exact same rules with zero logic drift.

### Pandas & Data Quality

**Q6. What is the difference between `df.duplicated()` and `df.duplicated(keep=False)` in your project?**
> **A:** `df.duplicated()` (default `keep='first'`) marks only the extra copy as `True`, which is useful for reporting how many duplicate copies exist (`count = 1`). `df.duplicated(keep=False)` marks *all* rows involved in the duplicate so both matching customer records receive `Medium` risk in `classify_risk()`.

**Q7. Why do you use `pd.to_numeric(series, errors="coerce")`?**
> **A:** If an uploaded CSV contains text like `"N/A"` or `"abc"` inside `age` or `salary`, standard numeric comparisons (`< 18`) would raise a `TypeError`. `errors="coerce"` safely converts unparseable strings to `NaN`, allowing quality checks and median imputation to handle them cleanly.

**Q8. Why did you choose median imputation over mean imputation for missing numerical values?**
> **A:** Financial datasets often contain extreme outliers (like a `900,000` transaction amount). The mean is sensitive to extreme values and would get pulled upward, whereas the median represents the true center of the distribution and remains robust against outliers.

**Q9. What happens if an entire numerical feature column is `NaN`?**
> **A:** Median imputation cannot compute a median from all-`NaN` values (`median()` returns `NaN`). In `prepare_anomaly_features()`, I explicitly check `if features[col].isna().all(): raise ValueError(...)` so the user gets a clear validation error instead of a cryptic Scikit-learn crash.

**Q10. How do you prevent missing emails from being flagged as both `Missing Value` and `Invalid Email`?**
> **A:** In `get_invalid_email_mask()`, I combine `emails.notna()` with `~stripped.str.match(EMAIL_REGEX.pattern, na=False)`. That way, `None`/`NaN` emails are caught once by `check_missing_values()`, while non-null malformed strings like `"rahul@gmail"` are caught by `check_invalid_email()`.

### Machine Learning & Isolation Forest

**Q11. How does Isolation Forest detect anomalies mathematically/conceptually?**
> **A:** It builds an ensemble of random binary isolation trees. At each node, it randomly selects a feature and a split threshold between the feature's min and max. Points that are sparse and far from normal clusters require fewer splits (shorter path length from root to leaf) to isolate, yielding lower/negative anomaly scores.

**Q12. What do `anomaly_prediction` and `anomaly_score` mean in Scikit-learn's `IsolationForest`?**
> **A:** `predict()` returns `-1` for detected outliers and `1` for normal observations (inliers). `decision_function()` returns a continuous score where values `< 0` correspond to outliers (`-1`) and larger positive values indicate more normal records.

**Q13. What does the `contamination=0.05` parameter control?**
> **A:** `contamination` tells `IsolationForest` the expected proportion of outliers in the dataset (5% by default) to set the decision threshold separating `1` from `-1`. In the dashboard sidebar, users can adjust it between `0.01` and `0.25`.

**Q14. Why do you set `random_state=42` in `IsolationForest`?**
> **A:** Isolation Forest relies on random feature and split selection. Setting `random_state=42` makes tree construction deterministic and reproducible across dashboard refreshes, CLI runs, and automated tests.

**Q15. Why didn't you treat `anomaly_prediction == -1` as confirmed fraud?**
> **A:** Isolation Forest is an unsupervised algorithm with no fraud labels—it only detects *statistical rarity* across salary, account balance, and transaction amount. A legitimate high-net-worth transaction can still be a statistical outlier, so ML flags must trigger analyst review rather than automatic fraud labeling.

**Q16. Why did you only pass `salary`, `account_balance`, and `transaction_amount` to Isolation Forest instead of `age` or `city`?**
> **A:** Those three features represent continuous financial behavior where multi-feature outliers (e.g., low salary with massive transaction) are meaningful. Categorical fields like `city` would require encoding, and `age` already has strict domain bounds (`18`–`100`) enforced cleanly by rule-based checks.

**Q17. Does Isolation Forest require feature scaling like `StandardScaler`?**
> **A:** Unlike distance-based algorithms (KNN, K-Means, SVM), tree-based models split one feature at a time using axis-parallel thresholds. Monotonic scaling does not change how easily an outlier is isolated along any single axis, so Isolation Forest is naturally scale-invariant.

### Risk Classification & Pipeline Design

**Q18. How do you guarantee High risk always takes priority over Medium risk?**
> **A:** Instead of mutating `risk_level` sequentially inside a loop (which caused Medium rules to overwrite High rules in early versions), `classify_risk()` computes independent boolean masks `high_mask` and `medium_mask` and evaluates `np.select([high_mask, medium_mask], ["High", "Medium"], default="Low")`.

**Q19. What triggers High, Medium, and Low risk in your system?**
> **A:** High risk: invalid age (`< 18` or `> 100`), invalid salary (`<= 0`), unusual transaction (`< 0` or `> threshold`), or ML anomaly (`-1`). Medium risk: missing values in core columns, duplicate records, or malformed email. Low risk: records passing all rules with `anomaly_prediction == 1`.

**Q20. How does `risk_reasons` improve enterprise usability?**
> **A:** A single label like `"High"` doesn't tell an analyst what to fix. Building a semicolon-separated `risk_reasons` column (e.g., `"Invalid Age; Invalid Email"`) provides full auditability—even showing secondary Medium issues alongside a primary High trigger.

### Pytest & Software Testing

**Q21. Why did `python -m pytest -v` originally collect 0 items, and how did you fix it?**
> **A:** There was no `tests/` directory with `test_*` functions—only a manual print script in `src/`. I created a dedicated `tests/` package with `conftest.py` fixtures and `test_*.py` modules containing assertions on reusable backend functions.

**Q22. How do you keep Pytest tests fast, isolated, and deterministic?**
> **A:** Tests use small temporary in-memory DataFrames from `tests/conftest.py` (never reading or modifying `data/customer_data.csv`), use fixed `random_state=42`, and test clearly separated normal vs. extreme outlier clusters.

**Q23. What edge cases did you cover in your test suite?**
> **A:** Empty DataFrames, missing required columns, all-`NaN` numerical columns, missing numerical values imputed by median, `NaN` vs. invalid email format, boundary ages (`17`, `18`, `100`, `101`), zero/negative salaries, negative transactions, High-over-Medium priority conflicts, and invalid/empty CSV uploads.

**Q24. How do you test Matplotlib charts in a headless CI environment?**
> **A:** By configuring `matplotlib.use("Agg")` in `tests/test_dashboard_helpers.py`, the chart functions render off-screen without requiring a GUI display server.

### Streamlit Dashboard & UI/UX

**Q25. How is the Streamlit dashboard structured for usability?**
> **A:** It uses sidebar navigation to separate 4 focused workspaces—`Overview & KPIs`, `Data Quality Summary`, `ML Anomaly Detection`, and `Customer Risk Explorer`—preventing page clutter while giving analysts KPIs, charts, search/multi-filters, and CSV exports in one click.

**Q26. How do you prevent Matplotlib memory leaks in a long-running Streamlit app?**
> **A:** After calling `st.pyplot(fig, use_container_width=True)`, I explicitly call `plt.close(fig)` so figures are released from Matplotlib's internal figure manager across reruns.

### GenAI & Production Scaling (Interview Extensions)

**Q27. How could you integrate GenAI / LLMs into this project in the future?**
> **A:** I could add a GenAI review copilot that takes a flagged customer's structured `risk_reasons`, feature values, and `anomaly_score` as grounded context and generates an analyst-ready investigation summary or remediation email draft—while keeping deterministic rules and Isolation Forest as the auditable scoring layer.

**Q28. What would you change to scale this tool from 100 rows to 10 million rows in production?**
> **A:** I would move ingestion and rule checks to **DuckDB, Polars, or PySpark**, persist results in **PostgreSQL/MySQL via SQLAlchemy**, train Isolation Forest offline on representative historical batches (`joblib` artifact) instead of refitting per UI rerun, and run scoring asynchronously via scheduled jobs or APIs.
