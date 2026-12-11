"""Export placement KPIs, analytics breakdowns, and ML metrics as CSV, XLSX, or PDF (Module 7)."""

from __future__ import annotations

import csv
import io
from typing import Any

from fpdf import FPDF
from openpyxl import Workbook


def build_csv_report(analytics: dict[str, Any], ml_metrics: dict[str, Any]) -> bytes:
    """Serialize filtered KPIs, branch/tier summaries, and ML metrics into CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    s = analytics.get("summary", {})
    f = analytics.get("filters", {})
    sal = ml_metrics.get("salary_regression", {})

    writer.writerow(["Section", "Metric / Label", "Value", "Extra"])
    writer.writerow(["Filters", "Branch / Tier / Status", f"{f.get('branch')} | {f.get('college_tier')} | {f.get('status')}", ""])
    writer.writerow(["KPI", "Total Students", s.get("total_students"), ""])
    writer.writerow(["KPI", "Placed Students", s.get("placed_count"), f"{s.get('placement_rate')}%"])
    writer.writerow(["KPI", "Average CGPA", s.get("avg_cgpa"), ""])
    writer.writerow(["KPI", "Average Coding Score", s.get("avg_coding_score"), ""])
    writer.writerow(["KPI", "Average Salary (LPA)", s.get("avg_salary_lpa"), f"Max: {s.get('max_salary_lpa')} LPA"])
    writer.writerow(["ML", "Classifier Accuracy", f"{ml_metrics.get('accuracy')}%", f"LR Baseline: {ml_metrics.get('baseline_accuracy')}%"])
    writer.writerow(["ML", "Salary Regressor R2", sal.get("r2"), f"MAE={sal.get('mae_lpa')} LPA, RMSE={sal.get('rmse_lpa')} LPA"])

    for row in analytics.get("by_branch", []):
        writer.writerow(["By Branch", row["label"], f"{row['placement_rate']}%", f"Placed {row['placed']}/{row['total']}, Avg {row['avg_salary_lpa']} LPA"])

    for row in analytics.get("by_tier", []):
        writer.writerow(["By College Tier", row["label"], f"{row['placement_rate']}%", f"Placed {row['placed']}/{row['total']}, Avg {row['avg_salary_lpa']} LPA"])

    for row in analytics.get("top_companies", []):
        writer.writerow(["Top Companies", row["company"], f"{row['hires']} hires", f"Avg {row['avg_salary_lpa']} LPA"])

    return buf.getvalue().encode("utf-8")


def build_xlsx_report(analytics: dict[str, Any], ml_metrics: dict[str, Any]) -> bytes:
    """Serialize placement analytics and ML evaluation into a multi-sheet Excel workbook."""
    wb = Workbook()
    ws_kpi = wb.active
    ws_kpi.title = "Summary & ML"
    ws_kpi.append(["Category", "Metric", "Value", "Notes"])

    s = analytics.get("summary", {})
    f = analytics.get("filters", {})
    sal = ml_metrics.get("salary_regression", {})

    ws_kpi.append(["Filter", "Branch / Tier / Status", f"{f.get('branch')} | {f.get('college_tier')} | {f.get('status')}", ""])
    ws_kpi.append(["KPI", "Total Students", s.get("total_students"), ""])
    ws_kpi.append(["KPI", "Placed Count", s.get("placed_count"), f"{s.get('placement_rate')}%"])
    ws_kpi.append(["KPI", "Average CGPA", s.get("avg_cgpa"), ""])
    ws_kpi.append(["KPI", "Average Coding Score", s.get("avg_coding_score"), ""])
    ws_kpi.append(["KPI", "Average Salary (LPA)", s.get("avg_salary_lpa"), f"Range: {s.get('min_salary_lpa')} - {s.get('max_salary_lpa')} LPA"])
    ws_kpi.append(["ML Classifier", "RandomForest Accuracy (%)", ml_metrics.get("accuracy"), f"Logistic Baseline: {ml_metrics.get('baseline_accuracy')}%"])
    ws_kpi.append(["ML Regressor", "RandomForestRegressor R2", sal.get("r2"), f"MAE={sal.get('mae_lpa')} LPA, RMSE={sal.get('rmse_lpa')} LPA"])

    ws_branch = wb.create_sheet("By Branch & Tier")
    ws_branch.append(["Dimension", "Label", "Total", "Placed", "Placement Rate (%)", "Avg Salary (LPA)", "Avg CGPA"])
    for r in analytics.get("by_branch", []):
        ws_branch.append(["Branch", r["label"], r["total"], r["placed"], r["placement_rate"], r["avg_salary_lpa"], r["avg_cgpa"]])
    for r in analytics.get("by_tier", []):
        ws_branch.append(["College Tier", r["label"], r["total"], r["placed"], r["placement_rate"], r["avg_salary_lpa"], r["avg_cgpa"]])

    ws_comp = wb.create_sheet("Companies & Roles")
    ws_comp.append(["Type", "Name", "Count / Hires", "Avg Salary (LPA)", "Details"])
    for c in analytics.get("top_companies", []):
        ws_comp.append(["Company", c["company"], c["hires"], c["avg_salary_lpa"], c.get("roles", "")])
    for role in analytics.get("job_roles", []):
        ws_comp.append(["Job Role", role["label"], role["placed"], role["avg_salary_lpa"], f"Rate: {role['placement_rate']}%"])

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def build_pdf_report(analytics: dict[str, Any], ml_metrics: dict[str, Any]) -> bytes:
    """Render an executive placement analytics and ML report as PDF bytes using fpdf2."""
    s = analytics.get("summary", {})
    f = analytics.get("filters", {})
    sal = ml_metrics.get("salary_regression", {})

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "CampusPlacementAI - Executive Analytics Report", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        7,
        f"Filters -> Branch: {f.get('branch')} | College Tier: {f.get('college_tier')} | Status: {f.get('status')}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Key Placement KPIs", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    kpi_lines = [
        f"Total Students: {s.get('total_students')}   |   Placed: {s.get('placed_count')} ({s.get('placement_rate')}%)",
        f"Average CGPA: {s.get('avg_cgpa')}   |   Average Coding Score: {s.get('avg_coding_score')}",
        f"Average Salary: {s.get('avg_salary_lpa')} LPA   |   Range: {s.get('min_salary_lpa')} - {s.get('max_salary_lpa')} LPA",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, line, new_x="LMARGIN", new_y="NEXT")

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Machine Learning Evaluation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        f"Classification: RandomForest {ml_metrics.get('accuracy')}% vs LogisticRegression {ml_metrics.get('baseline_accuracy')}%",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        0,
        6,
        f"Salary Regression: R2={sal.get('r2')}, MAE={sal.get('mae_lpa')} LPA, RMSE={sal.get('rmse_lpa')} LPA",
        new_x="LMARGIN",
        new_y="NEXT",
    )

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Placement Breakdown by Branch", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for row in analytics.get("by_branch", []):
        pdf.cell(
            0,
            6,
            f"  - {row['label']}: {row['placed']}/{row['total']} placed ({row['placement_rate']}%) | Avg {row['avg_salary_lpa']} LPA",
            new_x="LMARGIN",
            new_y="NEXT",
        )

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "4. Top Recruiting Companies", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for c in analytics.get("top_companies", [])[:8]:
        pdf.cell(
            0,
            6,
            f"  - {c['company']}: {c['hires']} hires | Avg {c['avg_salary_lpa']} LPA",
            new_x="LMARGIN",
            new_y="NEXT",
        )

    return bytes(pdf.output())
