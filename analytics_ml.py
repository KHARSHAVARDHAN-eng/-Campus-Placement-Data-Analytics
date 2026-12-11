"""SQL analytics, custom dashboard queries, ML classification + salary regression, and skill gap analysis."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_setup import DB_PATH, ROLE_PROFILES, get_connection

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|DETACH|CREATE|REPLACE|TRUNCATE|VACUUM|REINDEX|PRAGMA)\b",
    re.IGNORECASE,
)
SQL_COMMENT_PATTERN = re.compile(r"(--[^\n]*|/\*.*?\*/)", re.DOTALL)


class UnsafeSQLError(ValueError):
    """Raised when a user-supplied SQL query violates read-only safety rules."""


def _build_filter_clause(
    branch: str | None = None,
    college_tier: str | None = None,
    status: str | None = None,
) -> tuple[str, list[Any]]:
    """Build parameterized SQL WHERE clause for optional dashboard filters."""
    clauses: list[str] = []
    params: list[Any] = []
    if branch and branch.lower() != "all":
        clauses.append("s.branch = ?")
        params.append(branch)
    if college_tier and college_tier.lower() != "all":
        clauses.append("s.college_tier = ?")
        params.append(college_tier)
    if status and status.lower() != "all":
        clauses.append("p.status = ?")
        params.append(status)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def _grouped_sql(
    conn: sqlite3.Connection,
    expr: str,
    where_sql: str,
    params: list[Any],
    extra_cond: str = "",
) -> list[dict[str, Any]]:
    combined_where = where_sql
    if extra_cond:
        combined_where = f"{where_sql} AND {extra_cond}" if where_sql else f"WHERE {extra_cond}"
    rows = conn.execute(
        f"""
        SELECT
            {expr} AS label,
            COUNT(*) AS total,
            SUM(CASE WHEN p.placed = 1 THEN 1 ELSE 0 END) AS placed,
            SUM(CASE WHEN p.placed = 0 THEN 1 ELSE 0 END) AS not_placed,
            ROUND(100.0 * SUM(CASE WHEN p.placed = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS placement_rate,
            ROUND(AVG(CASE WHEN p.placed = 1 THEN p.salary_lpa END), 2) AS avg_salary_lpa,
            ROUND(AVG(CASE WHEN p.placed = 1 THEN p.salary END), 2) AS avg_salary,
            ROUND(AVG(s.cgpa), 2) AS avg_cgpa,
            ROUND(AVG(s.coding_score), 2) AS avg_coding_score
        FROM students s
        JOIN placements p ON p.sl_no = s.sl_no
        {combined_where}
        GROUP BY {expr}
        ORDER BY placement_rate DESC, total DESC
        """,
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def compute_sql_analytics(
    db_path: Path | str = DB_PATH,
    branch: str | None = None,
    college_tier: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Compute filtered SQL exploratory aggregations, chart series, and correlations."""
    where_sql, params = _build_filter_clause(branch=branch, college_tier=college_tier, status=status)

    with get_connection(db_path) as conn:
        branches = [r[0] for r in conn.execute("SELECT DISTINCT branch FROM students ORDER BY branch").fetchall()]
        tiers = [r[0] for r in conn.execute("SELECT DISTINCT college_tier FROM students ORDER BY college_tier").fetchall()]

        summary_row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_students,
                SUM(CASE WHEN p.placed = 1 THEN 1 ELSE 0 END) AS placed_count,
                SUM(CASE WHEN p.placed = 0 THEN 1 ELSE 0 END) AS not_placed_count,
                ROUND(
                    COALESCE(100.0 * SUM(CASE WHEN p.placed = 1 THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0), 0.0),
                    2
                ) AS placement_rate,
                ROUND(AVG(s.cgpa), 2) AS avg_cgpa,
                ROUND(AVG(s.coding_score), 2) AS avg_coding_score,
                ROUND(AVG(s.communication_score), 2) AS avg_communication_score,
                ROUND(AVG(s.aptitude_score), 2) AS avg_aptitude_score,
                ROUND(AVG(CASE WHEN p.placed = 1 THEN p.salary_lpa END), 2) AS avg_salary_lpa,
                ROUND(AVG(CASE WHEN p.placed = 1 THEN p.salary END), 2) AS avg_salary,
                ROUND(MIN(CASE WHEN p.placed = 1 THEN p.salary_lpa END), 2) AS min_salary_lpa,
                ROUND(MAX(CASE WHEN p.placed = 1 THEN p.salary_lpa END), 2) AS max_salary_lpa
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            {where_sql}
            """,
            params,
        ).fetchone()

        by_branch = _grouped_sql(conn, "s.branch", where_sql, params)
        by_tier = _grouped_sql(conn, "s.college_tier", where_sql, params)
        by_degree = _grouped_sql(conn, "s.degree_t", where_sql, params)
        by_workex = _grouped_sql(conn, "s.workex", where_sql, params)
        by_specialisation = _grouped_sql(conn, "s.specialisation", where_sql, params)
        job_roles = _grouped_sql(conn, "p.job_role", where_sql, params, extra_cond="p.job_role IS NOT NULL")

        placed_cond = "p.placed = 1 AND p.company_type IS NOT NULL"
        ctype_where = f"{where_sql} AND {placed_cond}" if where_sql else f"WHERE {placed_cond}"
        company_mix_rows = conn.execute(
            f"""
            SELECT
                p.company_type AS label,
                COUNT(*) AS count,
                ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            {ctype_where}
            GROUP BY p.company_type
            ORDER BY count DESC
            """,
            params,
        ).fetchall()
        total_hires = sum(r["count"] for r in company_mix_rows) or 1
        company_mix = [
            {
                "label": r["label"],
                "count": int(r["count"]),
                "pct": round(100.0 * r["count"] / total_hires, 2),
                "avg_salary_lpa": r["avg_salary_lpa"],
            }
            for r in company_mix_rows
        ]

        comp_cond = "p.placed = 1 AND p.company_name IS NOT NULL"
        comp_where = f"{where_sql} AND {comp_cond}" if where_sql else f"WHERE {comp_cond}"
        top_companies = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT
                    p.company_name AS company,
                    COUNT(*) AS hires,
                    ROUND(AVG(p.salary_lpa), 2) AS avg_salary_lpa,
                    ROUND(AVG(p.salary), 2) AS avg_salary,
                    MAX(p.salary_lpa) AS max_salary_lpa,
                    GROUP_CONCAT(DISTINCT p.job_role) AS roles
                FROM students s
                JOIN placements p ON p.sl_no = s.sl_no
                {comp_where}
                GROUP BY p.company_name
                ORDER BY hires DESC, avg_salary_lpa DESC
                LIMIT 10
                """,
                params,
            ).fetchall()
        ]

        df = pd.read_sql_query(
            f"""
            SELECT
                s.cgpa, s.ssc_p, s.hsc_p, s.degree_p, s.etest_p, s.mba_p,
                s.coding_score, s.communication_score, s.aptitude_score, s.resume_score,
                p.placed, p.salary_lpa, p.salary
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            {where_sql}
            """,
            conn,
            params=params,
        )

    placed_df = df[df["placed"] == 1]
    not_placed_df = df[df["placed"] == 0]

    assessment_cols = [
        ("coding_score", "Coding Score"),
        ("communication_score", "Communication"),
        ("aptitude_score", "Aptitude"),
        ("resume_score", "Resume Score"),
    ]
    assessment_averages = [
        {
            "metric": col,
            "label": label,
            "placed_mean": round(float(placed_df[col].mean()), 2) if len(placed_df) else 0.0,
            "unplaced_mean": round(float(not_placed_df[col].mean()), 2) if len(not_placed_df) else 0.0,
        }
        for col, label in assessment_cols
    ]

    score_cols = ["cgpa", "coding_score", "communication_score", "aptitude_score", "resume_score"]
    score_stats: list[dict[str, Any]] = []
    for col in score_cols:
        if len(df) == 0:
            score_stats.append(
                {
                    "metric": col,
                    "overall_mean": 0.0,
                    "placed_mean": 0.0,
                    "not_placed_mean": 0.0,
                    "corr_with_placement": 0.0,
                    "corr_with_salary": 0.0,
                }
            )
            continue
        corr_p = float(df[col].corr(df["placed"])) if df["placed"].nunique() > 1 else 0.0
        corr_s = float(placed_df[col].corr(placed_df["salary_lpa"])) if len(placed_df) > 1 else 0.0
        score_stats.append(
            {
                "metric": col,
                "overall_mean": round(float(df[col].mean()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "placed_mean": round(float(placed_df[col].mean()), 2) if len(placed_df) else 0.0,
                "not_placed_mean": round(float(not_placed_df[col].mean()), 2) if len(not_placed_df) else 0.0,
                "corr_with_placement": 0.0 if np.isnan(corr_p) else round(corr_p, 4),
                "corr_with_salary": 0.0 if np.isnan(corr_s) else round(corr_s, 4),
            }
        )

    # Salary LPA histogram bins
    sal_series = placed_df["salary_lpa"].dropna()
    bins = [(0, 5, "0–5 LPA"), (5, 8, "5–8 LPA"), (8, 12, "8–12 LPA"), (12, 16, "12–16 LPA"), (16, 22, "16–22 LPA"), (22, 1000, "22+ LPA")]
    salary_histogram = []
    for low, high, label in bins:
        cnt = int(((sal_series >= low) & (sal_series < high)).sum()) if len(sal_series) else 0
        salary_histogram.append({"label": label, "count": cnt})

    return {
        "filters": {
            "branch": branch or "All",
            "college_tier": college_tier or "All",
            "status": status or "All",
            "available_branches": branches,
            "available_tiers": tiers,
        },
        "summary": dict(summary_row) if summary_row else {},
        "by_branch": by_branch,
        "by_tier": by_tier,
        "company_mix": company_mix,
        "job_roles": job_roles,
        "assessment_averages": assessment_averages,
        "salary_histogram": salary_histogram,
        "by_degree": by_degree,
        "by_workex": by_workex,
        "by_specialisation": by_specialisation,
        "top_companies": top_companies,
        "score_stats": score_stats,
    }


def compute_custom_chart(
    x_dim: str,
    y_metric: str,
    db_path: Path | str = DB_PATH,
    branch: str | None = None,
    college_tier: str | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Compute a user-configured chart dataset for the Custom Dashboard Builder."""
    dim_map = {
        "branch": "s.branch",
        "college_tier": "s.college_tier",
        "company_type": "COALESCE(p.company_type, 'Unplaced')",
        "job_role": "COALESCE(p.job_role, 'Unspecified')",
        "workex": "s.workex",
        "gender": "s.gender",
    }
    metric_map = {
        "placement_rate": "ROUND(100.0 * SUM(CASE WHEN p.placed = 1 THEN 1 ELSE 0 END) / COUNT(*), 2)",
        "avg_salary_lpa": "ROUND(COALESCE(AVG(CASE WHEN p.placed = 1 THEN p.salary_lpa END), 0.0), 2)",
        "avg_cgpa": "ROUND(AVG(s.cgpa), 2)",
        "avg_coding_score": "ROUND(AVG(s.coding_score), 2)",
        "count": "COUNT(*)",
    }
    if x_dim not in dim_map:
        raise ValueError(f"Unsupported X dimension: {x_dim}")
    if y_metric not in metric_map:
        raise ValueError(f"Unsupported Y metric: {y_metric}")

    where_sql, params = _build_filter_clause(branch=branch, college_tier=college_tier, status=status)
    x_expr = dim_map[x_dim]
    y_expr = metric_map[y_metric]

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT {x_expr} AS label, {y_expr} AS value
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            {where_sql}
            GROUP BY {x_expr}
            ORDER BY value DESC
            """,
            params,
        ).fetchall()

    return {
        "x_dim": x_dim,
        "y_metric": y_metric,
        "labels": [str(r["label"]) for r in rows],
        "values": [float(r["value"] or 0.0) for r in rows],
    }


def validate_readonly_sql(query: str) -> str:
    """Validate that SQL contains a single read-only SELECT or WITH statement."""
    cleaned = SQL_COMMENT_PATTERN.sub(" ", query or "").strip()
    cleaned = cleaned.rstrip(";").strip()

    if not cleaned:
        raise UnsafeSQLError("SQL query cannot be empty.")

    if ";" in cleaned:
        raise UnsafeSQLError("Multiple SQL statements are not allowed.")

    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise UnsafeSQLError(
            "Mutating or administrative SQL statements (DROP, DELETE, UPDATE, INSERT, ALTER, ATTACH, PRAGMA) are blocked."
        )

    first_token = cleaned.split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"}:
        raise UnsafeSQLError("Only read-only SELECT or WITH queries are permitted.")

    return cleaned


def execute_readonly_sql(
    query: str,
    db_path: Path | str = DB_PATH,
    max_rows: int = 250,
) -> dict[str, Any]:
    """Execute a validated read-only SQL query using SQLite read-only URI mode."""
    validated_sql = validate_readonly_sql(query)
    resolved_path = Path(db_path).resolve()
    ro_uri = f"file:{resolved_path}?mode=ro"

    conn = sqlite3.connect(ro_uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(validated_sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [dict(row) for row in fetched[:max_rows]]
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
        }
    except sqlite3.Error as exc:
        raise UnsafeSQLError(f"SQL execution error: {exc}") from exc
    finally:
        conn.close()


class PlacementMLPipeline:
    """Train and evaluate Placement Classification + Salary LPA Regression pipelines."""

    NUMERIC_FEATURES = [
        "cgpa",
        "ssc_p",
        "hsc_p",
        "coding_score",
        "communication_score",
        "aptitude_score",
        "backlogs",
        "resume_score",
        "internships",
        "projects",
    ]
    CATEGORICAL_FEATURES = ["gender", "branch", "college_tier", "workex", "specialisation"]
    FEATURE_LABELS = {
        "cgpa": "CGPA",
        "ssc_p": "SSC (10th) %",
        "hsc_p": "HSC (12th) %",
        "coding_score": "Coding Score",
        "communication_score": "Communication",
        "aptitude_score": "Aptitude Score",
        "backlogs": "Active Backlogs",
        "resume_score": "Resume Score",
        "internships": "Internships",
        "projects": "Projects",
        "gender": "Gender",
        "branch": "Branch",
        "college_tier": "College Tier",
        "workex": "Work Experience",
        "specialisation": "Specialisation",
    }

    def __init__(self) -> None:
        self.rf_pipeline: Pipeline | None = None
        self.lr_pipeline: Pipeline | None = None
        self.salary_pipeline: Pipeline | None = None
        self.salary_residual_std: float = 1.5
        self.metrics: dict[str, Any] = {}

    def _build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    self.CATEGORICAL_FEATURES,
                ),
            ]
        )

    def fit_from_db(self, db_path: Path | str = DB_PATH) -> dict[str, Any]:
        """Load dataset from SQLite, fit Classification (RF+LR) & Salary Regression (RF)."""
        with get_connection(db_path) as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    s.cgpa, s.ssc_p, s.hsc_p, s.coding_score, s.communication_score,
                    s.aptitude_score, s.backlogs, s.resume_score, s.internships, s.projects,
                    s.gender, s.branch, s.college_tier, s.workex, s.specialisation,
                    p.placed, p.salary_lpa
                FROM students s
                JOIN placements p ON p.sl_no = s.sl_no
                ORDER BY s.sl_no ASC
                """,
                conn,
            )

        X = df[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
        y = df["placed"].astype(int)

        stratify_target = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_target
        )

        self.rf_pipeline = Pipeline(
            steps=[
                ("preprocessor", self._build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=80,
                        max_depth=10,
                        min_samples_leaf=3,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.lr_pipeline = Pipeline(
            steps=[
                ("preprocessor", self._build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )

        self.rf_pipeline.fit(X_train, y_train)
        self.lr_pipeline.fit(X_train, y_train)

        rf_preds = self.rf_pipeline.predict(X_test)
        lr_preds = self.lr_pipeline.predict(X_test)

        rf_acc = round(float(accuracy_score(y_test, rf_preds)) * 100.0, 2)
        lr_acc = round(float(accuracy_score(y_test, lr_preds)) * 100.0, 2)
        cm = confusion_matrix(y_test, rf_preds, labels=[0, 1]).tolist()
        report = classification_report(
            y_test,
            rf_preds,
            labels=[0, 1],
            target_names=["Not Placed", "Placed"],
            output_dict=True,
            zero_division=0,
        )

        # Feature importances aggregated across one-hot categories
        preprocessor: ColumnTransformer = self.rf_pipeline.named_steps["preprocessor"]
        rf_model: RandomForestClassifier = self.rf_pipeline.named_steps["classifier"]
        cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"]
        cat_feature_names = list(cat_encoder.get_feature_names_out(self.CATEGORICAL_FEATURES))
        all_names = self.NUMERIC_FEATURES + cat_feature_names

        grouped_imp: dict[str, float] = {f: 0.0 for f in self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES}
        for name, imp in zip(all_names, rf_model.feature_importances_):
            if name in self.NUMERIC_FEATURES:
                grouped_imp[name] += float(imp)
            else:
                for cat_col in self.CATEGORICAL_FEATURES:
                    if name.startswith(f"{cat_col}_"):
                        grouped_imp[cat_col] += float(imp)
                        break

        feature_importances = [
            {
                "feature": feat,
                "label": self.FEATURE_LABELS.get(feat, feat),
                "importance": round(val * 100.0, 2),
            }
            for feat, val in sorted(grouped_imp.items(), key=lambda item: item[1], reverse=True)
        ]

        # Salary Regression (trained on placed students with valid salary_lpa)
        placed_df = df[(df["placed"] == 1) & (df["salary_lpa"].notna())].copy()
        salary_metrics = {
            "model": "RandomForestRegressor",
            "r2": 0.0,
            "mae_lpa": 0.0,
            "rmse_lpa": 0.0,
            "train_size": 0,
            "test_size": 0,
            "target_mean_lpa": 0.0,
        }
        if len(placed_df) >= 10:
            Xs = placed_df[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
            ys = placed_df["salary_lpa"].astype(float)
            Xs_train, Xs_test, ys_train, ys_test = train_test_split(
                Xs, ys, test_size=0.2, random_state=42
            )
            self.salary_pipeline = Pipeline(
                steps=[
                    ("preprocessor", self._build_preprocessor()),
                    (
                        "regressor",
                        RandomForestRegressor(
                            n_estimators=80,
                            max_depth=10,
                            min_samples_leaf=3,
                            random_state=42,
                        ),
                    ),
                ]
            )
            self.salary_pipeline.fit(Xs_train, ys_train)
            sal_preds = self.salary_pipeline.predict(Xs_test)
            mae = float(mean_absolute_error(ys_test, sal_preds))
            rmse = float(math.sqrt(mean_squared_error(ys_test, sal_preds)))
            r2 = float(r2_score(ys_test, sal_preds))
            self.salary_residual_std = max(0.8, rmse)
            salary_metrics = {
                "model": "RandomForestRegressor",
                "r2": round(r2, 4),
                "mae_lpa": round(mae, 2),
                "rmse_lpa": round(rmse, 2),
                "train_size": int(len(Xs_train)),
                "test_size": int(len(Xs_test)),
                "target_mean_lpa": round(float(ys.mean()), 2),
            }
        else:
            self.salary_pipeline = None

        self.metrics = {
            "primary_model": "RandomForestClassifier",
            "baseline_model": "LogisticRegression",
            "accuracy": rf_acc,
            "baseline_accuracy": lr_acc,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "confusion_matrix": {
                "labels": ["Not Placed", "Placed"],
                "matrix": cm,
            },
            "classification_summary": {
                "not_placed": {
                    "precision": round(float(report["Not Placed"]["precision"]) * 100, 2),
                    "recall": round(float(report["Not Placed"]["recall"]) * 100, 2),
                    "f1": round(float(report["Not Placed"]["f1-score"]) * 100, 2),
                },
                "placed": {
                    "precision": round(float(report["Placed"]["precision"]) * 100, 2),
                    "recall": round(float(report["Placed"]["recall"]) * 100, 2),
                    "f1": round(float(report["Placed"]["f1-score"]) * 100, 2),
                },
            },
            "feature_importances": feature_importances,
            "salary_regression": salary_metrics,
        }
        return self.metrics

    def _normalize_candidate(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Support both full 21-col candidate inputs and legacy percentage-based inputs."""
        degree_p = float(candidate.get("degree_p", 72.0))
        etest_p = float(candidate.get("etest_p", 70.0))
        mba_p = float(candidate.get("mba_p", 68.0))
        workex = str(candidate.get("workex", "No"))

        cgpa = float(candidate.get("cgpa", round(degree_p / 10.0, 2)))
        return {
            "cgpa": cgpa,
            "ssc_p": float(candidate.get("ssc_p", 75.0)),
            "hsc_p": float(candidate.get("hsc_p", 74.0)),
            "coding_score": float(candidate.get("coding_score", etest_p)),
            "communication_score": float(candidate.get("communication_score", mba_p)),
            "aptitude_score": float(candidate.get("aptitude_score", etest_p)),
            "backlogs": int(candidate.get("backlogs", 0)),
            "resume_score": float(candidate.get("resume_score", round((degree_p + mba_p) / 2.0, 2))),
            "internships": int(candidate.get("internships", 2 if workex == "Yes" else 1)),
            "projects": int(candidate.get("projects", 3)),
            "gender": str(candidate.get("gender", "M")),
            "branch": str(candidate.get("branch", "CSE")),
            "college_tier": str(candidate.get("college_tier", "Tier 2")),
            "workex": workex,
            "specialisation": str(candidate.get("specialisation", "Mkt&Fin")),
        }

    def predict(self, candidate: dict[str, Any]) -> dict[str, Any]:
        """Predict placement probability AND estimated salary_lpa for a candidate."""
        if self.rf_pipeline is None or self.lr_pipeline is None:
            raise RuntimeError("ML pipeline has not been trained yet.")

        row = self._normalize_candidate(candidate)
        df = pd.DataFrame([row])

        rf_prob = float(self.rf_pipeline.predict_proba(df)[0][1]) * 100.0
        lr_prob = float(self.lr_pipeline.predict_proba(df)[0][1]) * 100.0
        rf_pred = bool(self.rf_pipeline.predict(df)[0] == 1)

        if self.salary_pipeline is not None:
            pred_lpa = max(3.0, float(self.salary_pipeline.predict(df)[0]))
        else:
            pred_lpa = 6.5

        margin = max(0.8, round(self.salary_residual_std * 0.65, 2))
        low_lpa = round(max(2.5, pred_lpa - margin), 2)
        high_lpa = round(pred_lpa + margin, 2)

        return {
            "placed": rf_pred,
            "status": "Placed" if rf_pred else "Not Placed",
            "probability": round(rf_prob, 2),
            "baseline_probability": round(lr_prob, 2),
            "model": "RandomForestClassifier",
            "predicted_salary_lpa": round(pred_lpa, 2),
            "salary_range_lpa": [low_lpa, high_lpa],
            "salary_model": "RandomForestRegressor",
        }


def analyze_skill_gap(candidate: dict[str, Any], db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Compare candidate metrics & skills against placed benchmarks for their role/branch."""
    target_role = str(candidate.get("job_role") or "Software Engineer")
    target_branch = str(candidate.get("branch") or "CSE")

    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                s.cgpa, s.coding_score, s.communication_score, s.aptitude_score,
                s.resume_score, s.internships, s.projects, s.backlogs,
                s.branch, s.skills_list, p.job_role, p.placed
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            WHERE p.placed = 1
            """,
            conn,
        )

    bench_df = df[(df["job_role"] == target_role) & (df["branch"] == target_branch)]
    scope = f"{target_role} ({target_branch})"
    if len(bench_df) < 5:
        bench_df = df[df["job_role"] == target_role]
        scope = f"{target_role} (All Branches)"
    if len(bench_df) < 5:
        bench_df = df
        scope = "Overall Placed Benchmark"

    metrics_spec = [
        ("cgpa", "CGPA", 10.0, False),
        ("coding_score", "Coding Score", 100.0, False),
        ("communication_score", "Communication Score", 100.0, False),
        ("aptitude_score", "Aptitude Score", 100.0, False),
        ("resume_score", "Resume Score", 100.0, False),
        ("internships", "Internships", 4.0, False),
        ("projects", "Projects", 6.0, False),
        ("backlogs", "Active Backlogs", 3.0, True),
    ]

    metric_gaps: list[dict[str, Any]] = []
    readiness_parts: list[float] = []
    actions: list[dict[str, Any]] = []

    for col, label, scale_max, lower_is_better in metrics_spec:
        cand_val = float(candidate.get(col, 0.0))
        bench_mean = round(float(bench_df[col].mean()), 2) if len(bench_df) else 0.0
        bench_p75 = round(float(np.percentile(bench_df[col].dropna(), 75)), 2) if len(bench_df) else bench_mean

        if lower_is_better:
            delta = round(bench_mean - cand_val, 2)
            status = "ahead" if cand_val <= bench_mean else "gap"
            ratio = 1.0 if cand_val <= bench_mean else max(0.0, 1.0 - (cand_val - bench_mean) / max(1.0, scale_max))
        else:
            delta = round(cand_val - bench_mean, 2)
            if cand_val >= bench_p75:
                status = "ahead"
            elif cand_val >= bench_mean * 0.95:
                status = "on_track"
            else:
                status = "gap"
            ratio = min(1.05, cand_val / max(1e-6, bench_mean)) if bench_mean > 0 else 1.0

        readiness_parts.append(min(100.0, max(0.0, ratio * 100.0)))
        metric_gaps.append(
            {
                "metric": col,
                "label": label,
                "candidate_value": round(cand_val, 2),
                "benchmark_mean": bench_mean,
                "benchmark_p75": bench_p75,
                "delta": delta,
                "status": status,
            }
        )

        if status == "gap":
            severity = abs(delta) / max(1.0, bench_mean if not lower_is_better else 1.0)
            priority = "High" if severity >= 0.15 or (col == "backlogs" and cand_val > 0) else "Medium"
            rec = (
                f"Clear {int(cand_val)} active backlog(s) before placement drives."
                if lower_is_better
                else f"Raise {label} from {cand_val:.1f} toward placed avg {bench_mean:.1f}."
            )
            actions.append({"priority": priority, "area": label, "recommendation": rec})

    # Skills comparison
    raw_skills = candidate.get("skills", "")
    if isinstance(raw_skills, str):
        cand_skills = [s.strip() for s in raw_skills.split(",") if s.strip()]
    else:
        cand_skills = [str(s).strip() for s in raw_skills if str(s).strip()]
    cand_skills_lower = {s.lower() for s in cand_skills}

    role_skills = ROLE_PROFILES.get(target_role, {}).get("skills", [])
    if not role_skills and len(bench_df):
        counter: Counter[str] = Counter()
        for row_skills in bench_df["skills_list"].dropna():
            for s in str(row_skills).split(","):
                if s.strip():
                    counter[s.strip()] += 1
        role_skills = [s for s, _ in counter.most_common(6)]

    matched_skills = [s for s in role_skills if s.lower() in cand_skills_lower]
    missing_skills = [s for s in role_skills if s.lower() not in cand_skills_lower]

    if missing_skills:
        actions.append(
            {
                "priority": "High" if len(missing_skills) >= 3 else "Medium",
                "area": "Core Role Skills",
                "recommendation": f"Add & practice key {target_role} skills: {', '.join(missing_skills[:4])}.",
            }
        )

    skill_coverage = (len(matched_skills) / len(role_skills) * 100.0) if role_skills else 100.0
    metric_readiness = sum(readiness_parts) / max(1, len(readiness_parts))
    readiness_score = round(min(100.0, 0.78 * metric_readiness + 0.22 * skill_coverage), 2)

    actions.sort(key=lambda a: 0 if a["priority"] == "High" else (1 if a["priority"] == "Medium" else 2))

    return {
        "target_job_role": target_role,
        "target_branch": target_branch,
        "benchmark_scope": scope,
        "benchmark_sample_size": int(len(bench_df)),
        "readiness_score": readiness_score,
        "skill_coverage_pct": round(skill_coverage, 2),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "metric_gaps": metric_gaps,
        "prioritized_actions": actions,
    }
