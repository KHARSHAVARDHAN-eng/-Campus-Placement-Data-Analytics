# CampusPlacementAI — Campus Placement Data Analytics & DSA Mini Search Engine

An end-to-end **DBMS + Machine Learning + DSA I & II + Agentic AI** web application built with **FastAPI**, **SQLite**, **Scikit-Learn**, **Tailwind CSS / Chart.js**, and optional **Hugging Face** integration.

---

## Core Modules

1. **Relational Database, 9,000-Row 21+ Column Schema & Versioning ([data_setup.py](data_setup.py))**
   - Initializes `campus_placements.db` with normalized tables (`students`, `placements`, `student_documents`), foreign-key constraints (`ON DELETE CASCADE`), lookup indexes, `import_versions`, `version_snapshots`, and `system_logs`.
   - Seeds **9,000 deterministic candidate records (`seed=42`)** covering `student_id`, `gender`, `branch`, `college_tier`, `cgpa`, `ssc_p`, `hsc_p`, `coding_score`, `communication_score`, `aptitude_score`, `backlogs`, `resume_score`, `internships`, `projects`, `workex`, `specialisation`, `skills_list`, `company_type`, `company_name`, `job_role`, `placed`, and `salary_lpa`.
   - Supports **CSV Upload, Auto Column Mapping, Transactional Import, and Dataset Version Switching**.

2. **Data Quality & IQR Validation Engine ([data_quality.py](data_quality.py))**
   - Rule-based **0–100 Quality Score** with point deductions, missing values audit, duplicate row & `student_id` checks, blocking errors vs. warnings, and non-destructive **IQR outlier detection** (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`) across `salary_lpa`, `backlogs`, `resume_score`, and `cgpa`.
   - Downloadable validation reports in CSV and JSON.

3. **Placement Analytics, Global Filters & Custom Dashboard Builder ([analytics_ml.py](analytics_ml.py))**
   - Dynamic filtering by **Branch**, **College Tier**, and **Placement Status** across KPIs (`Total Students`, `Placement Rate %`, `Avg CGPA`, `Avg Coding Score`, `Avg Salary LPA`) and **6 Chart.js visualizations** (Branch, College Tier, Company Mix donut, Job Roles, Placed vs. Unplaced Assessments, Salary LPA Histogram).
   - Interactive **Custom Dashboard Builder** supporting dynamic X dimensions, Y metrics, and chart types (`bar`, `line`, `doughnut`).

4. **ML Placement Classification, Salary Regression & Skill Gap Analysis ([analytics_ml.py](analytics_ml.py))**
   - **Classification:** `RandomForestClassifier` + `LogisticRegression` baseline (`80/20` stratified split, accuracy, confusion matrix, F1, feature importances).
   - **Salary Regression:** `RandomForestRegressor` predicting `salary_lpa` (`R²`, `MAE`, `RMSE`) with predicted salary ranges.
   - **Skill Gap Analyzer:** Benchmarks a candidate's scores and skills against placed peers in their target `job_role` and `branch`, returning a readiness score, matched/missing skills, and prioritized recommendations.

5. **DSA I & II Mini Search Engine ([search_engine.py](search_engine.py))**
   - In-memory **Inverted Index** (`term -> {doc_id: tf}`) comparing **TF-IDF Ranking** (`tf = raw_tf / doc_len`, smoothed `idf = log((N + 1) / (df + 1)) + 1`) side-by-side against **Simple Keyword Match**, with stopword filtering and `branch` / `college_tier` / `status` filters.

6. **Read-Only SQL Lab, Hugging Face AI Assistant, Agentic Workspace & Exports ([agent_workspace.py](agent_workspace.py), [report_exports.py](report_exports.py), [app.py](app.py))**
   - **Read-Only SQL Lab:** Validates single-statement `SELECT` / `WITH` queries and executes against SQLite in `?mode=ro` read-only URI mode.
   - **AI Assistant & Agentic Workspace:** Configurable `HF_API_TOKEN` / `HF_MODEL` with automatic deterministic local fallback and 5 structured tools (`query_placement_stats`, `run_readonly_sql`, `search_candidates`, `predict_candidate`, `analyze_skill_gap`) + step-by-step execution trace logs.
   - **Report Exports & Audit Logs:** Download filtered reports as **CSV**, **Excel (`.xlsx`)**, and **PDF**, plus live `system_logs` monitoring.

---

## Setup & Running Locally

```bash
# 1. Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Explicitly initialize/reset the 9,000-row SQLite database
python data_setup.py

# 4. Launch the FastAPI server
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in your browser.

---

## API Routes

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Light-first interactive dashboard covering all modules |
| `GET` | `/health` | Liveness check (`{"status": "ok"}`) |
| `GET` | `/api/analytics` | Filtered KPIs, 6 chart datasets, ML metrics & index stats |
| `GET` | `/api/analytics/custom` | Dynamic chart data for Custom Dashboard Builder |
| `POST` | `/api/predict` | Placement classification + `predicted_salary_lpa` & range |
| `POST` | `/api/skill-gap` | Candidate vs. placed benchmark skill gap analysis |
| `GET` | `/api/search` | Side-by-side TF-IDF vs. Keyword search with attribute filters |
| `POST` | `/api/sql` | Validated read-only `SELECT` / `WITH` SQL execution |
| `POST` | `/api/reindex` | Rebuild in-memory inverted index from SQLite |
| `POST` | `/api/dataset/preview` | Preview uploaded CSV and auto-suggest column mapping |
| `POST` | `/api/dataset/import` | Transactional CSV import into a new active version |
| `GET` | `/api/dataset/versions` | List stored dataset versions |
| `POST` | `/api/dataset/activate/{version_id}` | Activate a stored dataset version |
| `GET` | `/api/quality` | Data quality score, duplicates, missing audit & IQR outliers |
| `GET` | `/api/quality/report` | Download validation report (`csv` or `json`) |
| `POST` | `/api/ai/chat` | AI Assistant chat (Hugging Face or local analytical fallback) |
| `POST` | `/api/agent/run` | Multi-tool Agentic AI workflow with execution trace |
| `GET` | `/api/logs` | Recent system audit logs |
| `GET` | `/api/export/{fmt}` | Export filtered analytics report (`csv`, `xlsx`, `pdf`) |

---

## Running Automated Tests

```bash
.venv/bin/python -m pytest -v
```
