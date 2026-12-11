"""Comprehensive automated test suite for CampusPlacementAI & Mini Search Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from analytics_ml import (  # noqa: E402
    PlacementMLPipeline,
    UnsafeSQLError,
    analyze_skill_gap,
    compute_custom_chart,
    compute_sql_analytics,
    execute_readonly_sql,
    validate_readonly_sql,
)
from app import _bootstrap_state, app  # noqa: E402
from data_quality import evaluate_active_db_quality, evaluate_dataframe_quality  # noqa: E402
from data_setup import DB_PATH, get_connection, init_db  # noqa: E402
from search_engine import MiniSearchEngine  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def ensure_9000_db() -> None:
    """Ensure the workspace DB is initialized to the 9,000-row 21-column schema."""
    init_db(force_reset=False, db_path=DB_PATH)


def test_workspace_db_9000_rows_and_fk_integrity() -> None:
    """Verify campus_placements.db has 9,000 rows, 21+ columns, and zero FK violations."""
    assert DB_PATH.exists()
    with get_connection(DB_PATH) as conn:
        assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        placements = conn.execute("SELECT COUNT(*) FROM placements").fetchone()[0]
        docs = conn.execute("SELECT COUNT(*) FROM student_documents").fetchone()[0]
        versions = conn.execute("SELECT COUNT(*) FROM import_versions").fetchone()[0]
        assert students == 9000
        assert placements == 9000
        assert docs == 9000
        assert versions >= 1

        cols = {r[1] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
        assert {"student_id", "branch", "college_tier", "cgpa", "coding_score", "backlogs", "resume_score"} <= cols


def test_init_db_deterministic_and_fk_cascade(tmp_path: Path) -> None:
    """Verify init_db is deterministic, idempotent, and enforces ON DELETE CASCADE."""
    test_db = tmp_path / "test_placements.db"
    first = init_db(force_reset=True, db_path=test_db, csv_path=tmp_path / "missing.csv", default_count=120)
    assert first["status"] == "initialized"
    assert first["students"] == 120

    second = init_db(force_reset=False, db_path=test_db, csv_path=tmp_path / "missing.csv", default_count=120)
    assert second["status"] == "already_initialized"
    assert second["students"] == 120

    with get_connection(test_db) as conn:
        conn.execute("DELETE FROM students WHERE sl_no = 1")
        conn.commit()
        assert conn.execute("SELECT COUNT(*) FROM placements WHERE sl_no = 1").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM student_documents WHERE sl_no = 1").fetchone()[0] == 0


def test_data_quality_and_iqr_outliers() -> None:
    """Verify rule-based quality score, missing/duplicate audit, and IQR outlier detection."""
    report = evaluate_active_db_quality(db_path=DB_PATH)
    assert report["total_rows"] == 9000
    assert 80.0 <= report["quality_score"] <= 100.0
    assert report["blocking_errors"] == []
    assert report["duplicate_rows"] == 0
    assert report["duplicate_student_ids"] == 0
    iqr_cols = {item["column"]: item for item in report["iqr_outliers"]}
    assert {"salary_lpa", "backlogs", "resume_score", "cgpa"} <= set(iqr_cols.keys())
    assert iqr_cols["salary_lpa"]["outlier_count"] > 0

    import pandas as pd

    bad_df = pd.DataFrame(
        [
            {"student_id": "S1", "branch": "CSE", "cgpa": 8.0, "placed": 1, "salary_lpa": 10.0, "backlogs": 0, "resume_score": 80},
            {"student_id": "S1", "branch": "CSE", "cgpa": 8.0, "placed": 1, "salary_lpa": 10.0, "backlogs": 0, "resume_score": 80},
        ]
    )
    bad_report = evaluate_dataframe_quality(bad_df)
    assert bad_report["duplicate_rows"] == 1
    assert bad_report["duplicate_student_ids"] == 1
    assert len(bad_report["blocking_errors"]) >= 1


def test_search_engine_tfidf_vs_keyword_and_filters() -> None:
    """Verify inverted index TF-IDF vs Simple Keyword Match, stopwords, and attribute filters."""
    engine = MiniSearchEngine(use_stopwords=False)
    engine.add_document(1, "python spark etl", {"title": "Focused Spark", "branch": "CSE", "college_tier": "Tier 1", "status": "Placed"})
    engine.add_document(
        2,
        "python python python java sql excel tableau powerbi accounting communication",
        {"title": "Long Python", "branch": "IT", "college_tier": "Tier 2", "status": "Placed"},
    )

    res_filtered = engine.search_compare("python and spark", top_k=5, filter_stopwords=True)
    assert res_filtered["tokens"] == ["python", "spark"]
    assert res_filtered["keyword"]["results"][0]["title"] == "Focused Spark"
    assert res_filtered["tfidf"]["results"][0]["title"] == "Focused Spark"

    single_res = engine.search_compare("python", top_k=5, filter_stopwords=True)
    assert single_res["keyword"]["results"][0]["title"] == "Long Python"
    assert single_res["tfidf"]["results"][0]["title"] == "Focused Spark"

    branch_filtered = engine.search_compare("python", top_k=5, branch="IT")
    assert branch_filtered["tfidf"]["total_hits"] == 1
    assert branch_filtered["tfidf"]["results"][0]["branch"] == "IT"


def test_search_engine_build_and_reindex_from_db() -> None:
    """Verify build_from_db indexes all 9,000 docs cleanly without duplication."""
    engine = MiniSearchEngine(use_stopwords=False)
    stats1 = engine.build_from_db(db_path=DB_PATH)
    assert stats1["total_docs"] == 9000
    assert stats1["unique_terms"] > 0
    stats2 = engine.build_from_db(db_path=DB_PATH)
    assert stats2 == stats1


@pytest.mark.parametrize(
    "valid_sql",
    [
        "SELECT COUNT(*) AS cnt FROM students;",
        "WITH p AS (SELECT sl_no FROM placements WHERE placed = 1) SELECT COUNT(*) AS n FROM p",
        "-- comment\nSELECT student_id, branch, cgpa FROM students LIMIT 5;",
    ],
)
def test_readonly_sql_allows_select_and_with(valid_sql: str) -> None:
    """Verify valid SELECT and WITH statements pass validation."""
    assert validate_readonly_sql(valid_sql)
    out = execute_readonly_sql(valid_sql, db_path=DB_PATH)
    assert out["row_count"] >= 1


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "DROP TABLE students;",
        "DELETE FROM students WHERE sl_no = 1;",
        "UPDATE placements SET status = 'Placed';",
        "INSERT INTO students (sl_no) VALUES (999);",
        "ALTER TABLE students ADD COLUMN extra TEXT;",
        "ATTACH DATABASE ':memory:' AS mem;",
        "PRAGMA table_info(students);",
        "SELECT * FROM students; DROP TABLE placements;",
    ],
)
def test_readonly_sql_blocks_mutating_queries(unsafe_sql: str) -> None:
    """Verify mutating and administrative SQL statements are blocked."""
    with pytest.raises(UnsafeSQLError):
        execute_readonly_sql(unsafe_sql, db_path=DB_PATH)


def test_ml_classification_regression_and_skill_gap() -> None:
    """Verify RF classifier, RF salary regressor metrics, prediction bounds, and skill gap."""
    pipeline = PlacementMLPipeline()
    metrics = pipeline.fit_from_db(db_path=DB_PATH)

    assert 50.0 <= metrics["accuracy"] <= 100.0
    assert "salary_regression" in metrics
    assert metrics["salary_regression"]["r2"] > 0.3
    assert metrics["salary_regression"]["mae_lpa"] > 0.0

    pred = pipeline.predict(
        {
            "cgpa": 8.8,
            "coding_score": 89,
            "communication_score": 82,
            "aptitude_score": 84,
            "resume_score": 85,
            "backlogs": 0,
            "internships": 2,
            "projects": 4,
            "branch": "CSE",
            "college_tier": "Tier 1",
            "workex": "Yes",
        }
    )
    assert 0.0 <= pred["probability"] <= 100.0
    assert pred["predicted_salary_lpa"] >= 3.0
    assert len(pred["salary_range_lpa"]) == 2
    assert pred["salary_range_lpa"][0] < pred["salary_range_lpa"][1]

    gap = analyze_skill_gap(
        {
            "cgpa": 6.5,
            "coding_score": 50,
            "communication_score": 55,
            "aptitude_score": 58,
            "resume_score": 60,
            "internships": 0,
            "projects": 1,
            "backlogs": 1,
            "branch": "CSE",
            "job_role": "Software Engineer",
            "skills": "Python",
        },
        db_path=DB_PATH,
    )
    assert 0.0 <= gap["readiness_score"] <= 100.0
    assert len(gap["missing_skills"]) > 0
    assert len(gap["prioritized_actions"]) > 0


def test_filtered_analytics_and_custom_chart() -> None:
    """Verify filtered analytics endpoints and custom dashboard builder calculations."""
    full = compute_sql_analytics(db_path=DB_PATH)
    assert full["summary"]["total_students"] == 9000
    assert len(full["by_branch"]) == 6
    assert len(full["by_tier"]) == 3
    assert len(full["company_mix"]) == 4
    assert len(full["job_roles"]) >= 5
    assert len(full["assessment_averages"]) == 4
    assert len(full["salary_histogram"]) == 6

    cse_t1 = compute_sql_analytics(db_path=DB_PATH, branch="CSE", college_tier="Tier 1", status="Placed")
    assert 0 < cse_t1["summary"]["total_students"] < 9000
    assert cse_t1["summary"]["placement_rate"] == 100.0

    custom = compute_custom_chart("college_tier", "avg_salary_lpa", db_path=DB_PATH)
    assert len(custom["labels"]) == 3
    assert len(custom["values"]) == 3


def test_all_fastapi_endpoints_and_exports() -> None:
    """Verify all core, analytics, quality, ML, AI/agent, log, and export endpoints."""
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json() == {"status": "ok"}

        r_ana = client.get("/api/analytics?branch=CSE&college_tier=Tier+1")
        assert r_ana.status_code == 200
        assert r_ana.json()["sql"]["filters"]["branch"] == "CSE"

        r_cust = client.get("/api/analytics/custom?x_dim=branch&y_metric=avg_cgpa")
        assert r_cust.status_code == 200
        assert len(r_cust.json()["labels"]) == 6

        r_pred = client.post(
            "/api/predict",
            json={"cgpa": 8.4, "coding_score": 85, "branch": "CSE", "college_tier": "Tier 1"},
        )
        assert r_pred.status_code == 200
        assert "predicted_salary_lpa" in r_pred.json()
        assert client.post("/api/predict", json={"ssc_p": 130}).status_code == 422

        r_gap = client.post(
            "/api/skill-gap",
            json={"cgpa": 7.0, "coding_score": 55, "branch": "CSE", "job_role": "Data Scientist", "skills": "Python"},
        )
        assert r_gap.status_code == 200
        assert "readiness_score" in r_gap.json()

        r_search = client.get("/api/search?q=python+amazon&filter_stopwords=true&branch=CSE&limit=5")
        assert r_search.status_code == 200
        assert r_search.json()["tfidf"]["total_hits"] > 0

        assert client.post("/api/sql", json={"query": "SELECT COUNT(*) AS total FROM students;"}).json()["rows"] == [{"total": 9000}]
        assert client.post("/api/sql", json={"query": "DROP TABLE students;"}).status_code == 400
        assert client.post("/api/reindex").json()["index_stats"]["total_docs"] == 9000

        r_qual = client.get("/api/quality")
        assert r_qual.status_code == 200
        assert r_qual.json()["total_rows"] == 9000

        r_qcsv = client.get("/api/quality/report?format=csv")
        assert r_qcsv.status_code == 200
        assert "Quality Score" in r_qcsv.text

        # AI Assistant + Agentic Workspace (local deterministic fallback without token)
        r_chat = client.post("/api/ai/chat", json={"message": "Summarize branch placement and ML R2"})
        assert r_chat.status_code == 200
        assert r_chat.json()["provider"] == "local_fallback"
        assert len(r_chat.json()["reply"]) > 20

        r_agent = client.post(
            "/api/agent/run",
            json={"goal": "Predict placement and skill gap for CSE Tier 2 CGPA 7.5 coding 65 and search Python"},
        )
        assert r_agent.status_code == 200
        agent_data = r_agent.json()
        assert len(agent_data["trace"]) >= 3
        assert agent_data["final_answer"]

        # Exports: CSV, XLSX, PDF
        r_csv = client.get("/api/export/csv?branch=CSE")
        assert r_csv.status_code == 200
        assert "Total Students" in r_csv.text

        r_xlsx = client.get("/api/export/xlsx")
        assert r_xlsx.status_code == 200
        assert r_xlsx.content[:2] == b"PK"

        r_pdf = client.get("/api/export/pdf")
        assert r_pdf.status_code == 200
        assert r_pdf.content[:4] == b"%PDF"

        r_logs = client.get("/api/logs?limit=20")
        assert r_logs.status_code == 200
        assert len(r_logs.json()["logs"]) > 0


def test_csv_preview_import_and_version_switching(tmp_path: Path) -> None:
    """Verify CSV preview, transactional import, and version activation on an isolated DB."""
    iso_db = tmp_path / "iso.db"
    init_db(force_reset=True, db_path=iso_db, csv_path=tmp_path / "missing.csv", default_count=60)

    csv_content = (
        "student_id,gender,branch,college_tier,cgpa,coding_score,communication_score,"
        "aptitude_score,backlogs,resume_score,internships,projects,placed,salary_lpa,company_name,company_type,job_role,skills_list\n"
    )
    for i in range(1, 26):
        placed = 1 if i <= 18 else 0
        sal = round(5.5 + i * 0.4, 2) if placed else ""
        comp = "AcmeTech" if placed else ""
        ctype = "Top Tech" if placed else ""
        csv_content += f"CSV{i:03d},M,CSE,Tier 1,{7.0 + (i % 3)*0.6:.2f},{60 + i},{70 + (i % 15)},{68 + (i % 12)},0,76,1,3,{placed},{sal},{comp},{ctype},Software Engineer,\"Python, SQL\"\n"

    orig_db = getattr(app.state, "db_path", DB_PATH)
    try:
        _bootstrap_state(app, db_path=iso_db)
        with TestClient(app) as client:
            # TestClient lifespan resets DB_PATH; re-point to isolated DB
            _bootstrap_state(app, db_path=iso_db)

            r_prev = client.post(
                "/api/dataset/preview",
                files={"file": ("sample_25.csv", csv_content.encode("utf-8"), "text/csv")},
            )
            assert r_prev.status_code == 200
            prev = r_prev.json()
            assert prev["row_count"] == 25
            assert prev["suggested_mapping"]["student_id"] == "student_id"

            r_imp = client.post(
                "/api/dataset/import",
                files={"file": ("sample_25.csv", csv_content.encode("utf-8"), "text/csv")},
                data={"mapping": json.dumps(prev["suggested_mapping"])},
            )
            assert r_imp.status_code == 200
            imp = r_imp.json()
            assert imp["rows"] == 25
            assert imp["version_id"] == 2

            r_vers = client.get("/api/dataset/versions")
            assert len(r_vers.json()["versions"]) == 2

            r_act = client.post("/api/dataset/activate/1")
            assert r_act.status_code == 200
            assert r_act.json()["index_stats"]["total_docs"] == 60
    finally:
        _bootstrap_state(app, db_path=orig_db)
