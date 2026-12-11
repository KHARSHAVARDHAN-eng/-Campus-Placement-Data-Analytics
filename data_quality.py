"""Data Quality, Validation Scoring, and IQR Outlier Detection Engine (Module 1)."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_setup import DB_PATH, load_active_dataframe

IQR_COLUMNS = ["salary_lpa", "backlogs", "resume_score", "cgpa"]

CHECKLIST_COLUMNS = [
    "student_id",
    "gender",
    "branch",
    "college_tier",
    "cgpa",
    "coding_score",
    "communication_score",
    "aptitude_score",
    "backlogs",
    "resume_score",
    "placed",
    "salary_lpa",
]


def compute_iqr_outliers(df: pd.DataFrame, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Compute Q1, Q3, IQR bounds, and flagged outlier counts without removing rows."""
    target_cols = columns or IQR_COLUMNS
    results: list[dict[str, Any]] = []

    for col in target_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if col == "salary_lpa" and "placed" in df.columns:
            placed_mask = pd.to_numeric(df["placed"], errors="coerce").fillna(0) == 1
            series = pd.to_numeric(df.loc[placed_mask, col], errors="coerce").dropna()

        if len(series) < 4:
            results.append(
                {
                    "column": col,
                    "count": int(len(series)),
                    "q1": 0.0,
                    "q3": 0.0,
                    "iqr": 0.0,
                    "lower_bound": 0.0,
                    "upper_bound": 0.0,
                    "outlier_count": 0,
                    "outlier_pct": 0.0,
                    "min": float(series.min()) if len(series) else 0.0,
                    "max": float(series.max()) if len(series) else 0.0,
                    "sample_student_ids": [],
                }
            )
            continue

        q1 = float(np.percentile(series, 25))
        q3 = float(np.percentile(series, 75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_mask = (series < lower) | (series > upper)
        outlier_idx = series.index[outlier_mask]
        sample_ids: list[str] = []
        if "student_id" in df.columns and len(outlier_idx) > 0:
            sample_ids = [str(v) for v in df.loc[outlier_idx[:8], "student_id"].tolist()]

        outlier_count = int(outlier_mask.sum())
        results.append(
            {
                "column": col,
                "count": int(len(series)),
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outlier_count": outlier_count,
                "outlier_pct": round(100.0 * outlier_count / len(series), 2),
                "min": round(float(series.min()), 3),
                "max": round(float(series.max()), 3),
                "sample_student_ids": sample_ids,
            }
        )
    return results


def evaluate_dataframe_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Run rule-based validation checklist, missing/duplicate audit, and IQR review."""
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    blocking_errors: list[str] = []
    warnings: list[str] = []
    deductions: list[dict[str, Any]] = []

    if total_rows == 0:
        blocking_errors.append("Dataset contains zero rows.")
        return {
            "quality_score": 0.0,
            "grade": "Failed",
            "total_rows": 0,
            "total_cols": total_cols,
            "blocking_errors": blocking_errors,
            "warnings": warnings,
            "deductions": [{"rule": "non_empty_dataset", "points": 100, "detail": "No rows present"}],
            "missing_by_column": [],
            "duplicate_rows": 0,
            "duplicate_student_ids": 0,
            "iqr_outliers": [],
            "checklist": [],
        }

    score = 100.0

    # 1. Required columns check
    missing_req = [c for c in ["student_id", "branch", "cgpa", "placed"] if c not in df.columns]
    if missing_req:
        blocking_errors.append(f"Missing core required columns: {', '.join(missing_req)}")
        score -= 40.0
        deductions.append(
            {"rule": "required_columns", "points": 40.0, "detail": f"Missing: {', '.join(missing_req)}"}
        )

    # 2. Missing values audit (salary_lpa is expected NULL for unplaced students)
    missing_by_column: list[dict[str, Any]] = []
    unexpected_missing_total = 0
    for col in df.columns:
        if col == "salary_lpa" and "placed" in df.columns:
            placed_mask = pd.to_numeric(df["placed"], errors="coerce").fillna(0) == 1
            miss_count = int(df.loc[placed_mask, col].isna().sum())
            denom = max(1, int(placed_mask.sum()))
        elif col in {"company_name", "company_type"} and "placed" in df.columns:
            placed_mask = pd.to_numeric(df["placed"], errors="coerce").fillna(0) == 1
            miss_count = int(df.loc[placed_mask, col].isna().sum())
            denom = max(1, int(placed_mask.sum()))
        else:
            miss_count = int(df[col].isna().sum())
            denom = total_rows

        miss_pct = round(100.0 * miss_count / denom, 2)
        if col in CHECKLIST_COLUMNS or miss_count > 0:
            missing_by_column.append(
                {
                    "column": col,
                    "missing_count": miss_count,
                    "missing_pct": miss_pct,
                }
            )
        if col not in {"salary", "company", "company_name", "company_type", "role_title"}:
            unexpected_missing_total += miss_count

    if unexpected_missing_total > 0:
        penalty = min(20.0, round(unexpected_missing_total / max(1, total_rows) * 100.0, 2))
        score -= penalty
        warnings.append(f"Detected {unexpected_missing_total} missing cell(s) in non-nullable fields.")
        deductions.append(
            {
                "rule": "missing_values",
                "points": penalty,
                "detail": f"{unexpected_missing_total} missing values across required attributes",
            }
        )

    # 3. Duplicate rows & duplicate student_ids
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["student_id"].duplicated().sum()) if "student_id" in df.columns else 0
    if dup_rows > 0:
        penalty = min(15.0, round(dup_rows / total_rows * 100.0 + 2.0, 2))
        score -= penalty
        warnings.append(f"Found {dup_rows} exact duplicate row(s).")
        deductions.append({"rule": "duplicate_rows", "points": penalty, "detail": f"{dup_rows} duplicate rows"})

    if dup_ids > 0:
        blocking_errors.append(f"Found {dup_ids} duplicate student_id value(s).")
        score -= 20.0
        deductions.append(
            {"rule": "unique_student_id", "points": 20.0, "detail": f"{dup_ids} duplicate student IDs"}
        )

    # 4. Domain range sanity checks
    range_violations = 0
    if "cgpa" in df.columns:
        cgpa_num = pd.to_numeric(df["cgpa"], errors="coerce")
        bad_cgpa = int(((cgpa_num < 0) | (cgpa_num > 10)).sum())
        if bad_cgpa > 0:
            range_violations += bad_cgpa
            blocking_errors.append(f"{bad_cgpa} row(s) have CGPA outside [0, 10].")
    if "backlogs" in df.columns:
        bl_num = pd.to_numeric(df["backlogs"], errors="coerce")
        bad_bl = int((bl_num < 0).sum())
        if bad_bl > 0:
            range_violations += bad_bl
            blocking_errors.append(f"{bad_bl} row(s) have negative backlogs.")
    if range_violations > 0:
        score -= 15.0
        deductions.append(
            {"rule": "domain_bounds", "points": 15.0, "detail": f"{range_violations} out-of-range value(s)"}
        )

    # 5. IQR outlier review (informational + minor score deduction only for extreme rates)
    iqr_outliers = compute_iqr_outliers(df)
    total_outliers = sum(item["outlier_count"] for item in iqr_outliers)
    outlier_rate = (total_outliers / max(1, total_rows)) * 100.0
    if total_outliers > 0:
        warnings.append(
            f"IQR review flagged {total_outliers} outlier observation(s) across {', '.join(IQR_COLUMNS)} (retained without silent deletion)."
        )
        outlier_penalty = round(min(5.0, outlier_rate * 0.5), 2)
        if outlier_penalty > 0:
            score -= outlier_penalty
            deductions.append(
                {
                    "rule": "iqr_outliers",
                    "points": outlier_penalty,
                    "detail": f"{total_outliers} IQR-flagged values retained for review",
                }
            )

    final_score = round(max(0.0, min(100.0, score)), 2)
    grade = (
        "Excellent" if final_score >= 90 else ("Good" if final_score >= 75 else ("Fair" if final_score >= 50 else "Needs Fix"))
    )

    checklist = [
        {"check": "Non-empty dataset", "passed": total_rows > 0, "detail": f"{total_rows} rows"},
        {"check": "Core 21-col schema fields present", "passed": len(missing_req) == 0, "detail": "All required fields mapped"},
        {"check": "Unique student_id constraint", "passed": dup_ids == 0, "detail": f"{dup_ids} duplicate IDs"},
        {"check": "Zero full-row duplicates", "passed": dup_rows == 0, "detail": f"{dup_rows} duplicate rows"},
        {"check": "Zero unexpected missing values", "passed": unexpected_missing_total == 0, "detail": f"{unexpected_missing_total} missing"},
        {"check": "Domain range bounds valid", "passed": range_violations == 0, "detail": f"{range_violations} violations"},
    ]

    return {
        "quality_score": final_score,
        "grade": grade,
        "total_rows": total_rows,
        "total_cols": total_cols,
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "deductions": deductions,
        "missing_by_column": missing_by_column,
        "duplicate_rows": dup_rows,
        "duplicate_student_ids": dup_ids,
        "iqr_outliers": iqr_outliers,
        "checklist": checklist,
    }


def evaluate_active_db_quality(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Run data quality and IQR validation on the active SQLite dataset."""
    df = load_active_dataframe(db_path=db_path)
    return evaluate_dataframe_quality(df)


def format_quality_csv(report: dict[str, Any]) -> str:
    """Serialize data quality + IQR validation summary into CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Section", "Key", "Value", "Extra"])
    writer.writerow(["Summary", "Quality Score", report["quality_score"], report["grade"]])
    writer.writerow(["Summary", "Total Rows", report["total_rows"], f"{report['total_cols']} columns"])
    writer.writerow(["Summary", "Duplicate Rows", report["duplicate_rows"], f"Duplicate IDs: {report['duplicate_student_ids']}"])

    for chk in report.get("checklist", []):
        writer.writerow(["Checklist", chk["check"], "PASS" if chk["passed"] else "FAIL", chk["detail"]])

    for item in report.get("iqr_outliers", []):
        writer.writerow(
            [
                "IQR Outliers",
                item["column"],
                item["outlier_count"],
                f"Bounds [{item['lower_bound']}, {item['upper_bound']}], Q1={item['q1']}, Q3={item['q3']}",
            ]
        )

    for m in report.get("missing_by_column", []):
        writer.writerow(["Missing Values", m["column"], m["missing_count"], f"{m['missing_pct']}%"])

    return buf.getvalue()
