"""FastAPI backend and REST API contract for CampusPlacementAI & Mini Search Engine."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from agent_workspace import run_agent_workflow, run_ai_chat
from analytics_ml import (
    PlacementMLPipeline,
    UnsafeSQLError,
    analyze_skill_gap,
    compute_custom_chart,
    compute_sql_analytics,
    execute_readonly_sql,
)
from data_quality import evaluate_active_db_quality, format_quality_csv
from data_setup import (
    DB_PATH,
    activate_version,
    append_system_log,
    get_system_logs,
    import_csv_dataset,
    init_db,
    list_versions,
    preview_csv_upload,
)
from report_exports import build_csv_report, build_pdf_report, build_xlsx_report
from search_engine import MiniSearchEngine

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"


class PredictRequest(BaseModel):
    cgpa: float | None = Field(default=None, ge=0.0, le=10.0)
    ssc_p: float = Field(default=78.0, ge=0.0, le=100.0)
    hsc_p: float = Field(default=76.0, ge=0.0, le=100.0)
    degree_p: float = Field(default=76.0, ge=0.0, le=100.0)
    etest_p: float = Field(default=75.0, ge=0.0, le=100.0)
    mba_p: float = Field(default=70.0, ge=0.0, le=100.0)
    coding_score: float | None = Field(default=None, ge=0.0, le=100.0)
    communication_score: float | None = Field(default=None, ge=0.0, le=100.0)
    aptitude_score: float | None = Field(default=None, ge=0.0, le=100.0)
    resume_score: float | None = Field(default=None, ge=0.0, le=100.0)
    backlogs: int = Field(default=0, ge=0, le=20)
    internships: int | None = Field(default=None, ge=0, le=20)
    projects: int = Field(default=3, ge=0, le=30)
    gender: Literal["M", "F"] = "M"
    branch: str = "CSE"
    college_tier: Literal["Tier 1", "Tier 2", "Tier 3"] = "Tier 2"
    workex: Literal["Yes", "No"] = "No"
    specialisation: Literal["Mkt&Fin", "Mkt&HR"] = "Mkt&Fin"


class SkillGapRequest(BaseModel):
    cgpa: float = Field(default=7.2, ge=0.0, le=10.0)
    coding_score: float = Field(default=68.0, ge=0.0, le=100.0)
    communication_score: float = Field(default=68.0, ge=0.0, le=100.0)
    aptitude_score: float = Field(default=68.0, ge=0.0, le=100.0)
    resume_score: float = Field(default=68.0, ge=0.0, le=100.0)
    internships: int = Field(default=1, ge=0, le=20)
    projects: int = Field(default=2, ge=0, le=30)
    backlogs: int = Field(default=0, ge=0, le=20)
    branch: str = "CSE"
    job_role: str = "Software Engineer"
    skills: str | list[str] = "Python, SQL"


class SQLRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)


class AIChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    hf_token: str | None = Field(default=None, max_length=300)
    hf_model: str | None = Field(default=None, max_length=200)


class AgentRunRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=2000)
    candidate: dict[str, Any] | None = None
    sql_query: str | None = Field(default=None, max_length=2000)
    hf_token: str | None = Field(default=None, max_length=300)
    hf_model: str | None = Field(default=None, max_length=200)


def _refresh_models_and_index(target_app: FastAPI, db_path: Path) -> None:
    """Rebuild search index and retrain ML classifiers/regressor from SQLite."""
    search_engine = MiniSearchEngine(use_stopwords=False)
    search_engine.build_from_db(db_path=db_path)

    ml_pipeline = PlacementMLPipeline()
    ml_pipeline.fit_from_db(db_path=db_path)

    target_app.state.search_engine = search_engine
    target_app.state.ml_pipeline = ml_pipeline
    append_system_log(
        "ml",
        "train_models",
        (
            f"Trained RF Classifier ({ml_pipeline.metrics.get('accuracy')}%) & "
            f"Salary Regressor (R2={ml_pipeline.metrics.get('salary_regression', {}).get('r2')}); "
            f"indexed {search_engine.get_stats()['total_docs']} docs"
        ),
        db_path=db_path,
    )


def _bootstrap_state(target_app: FastAPI, db_path: Path = DB_PATH) -> None:
    """Initialize DB if needed, build search index, and train ML models."""
    db_info = init_db(force_reset=False, db_path=db_path)
    target_app.state.db_path = db_path
    target_app.state.db_info = db_info
    _refresh_models_and_index(target_app, db_path)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    _bootstrap_state(fastapi_app, db_path=DB_PATH)
    yield


app = FastAPI(
    title="CampusPlacementAI & DSA Mini Search Engine",
    description="DBMS + ML Classification & Salary Regression + Skill Gap + DSA Search + Agentic AI",
    version="2.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


def _ensure_bootstrapped() -> None:
    if not hasattr(app.state, "search_engine") or not hasattr(app.state, "ml_pipeline"):
        _bootstrap_state(app, db_path=DB_PATH)


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request) -> HTMLResponse:
    """Render the interactive CampusPlacementAI dashboard."""
    _ensure_bootstrapped()
    return templates.TemplateResponse(request, "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness health check."""
    return {"status": "ok"}


@app.get("/api/analytics")
async def get_analytics(
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    status: str = Query(default="All"),
) -> dict[str, object]:
    """Return filtered SQL analytics, ML evaluation metrics, and search index stats."""
    _ensure_bootstrapped()
    sql_analytics = compute_sql_analytics(
        db_path=app.state.db_path,
        branch=branch,
        college_tier=college_tier,
        status=status,
    )
    return {
        "sql": sql_analytics,
        "ml": app.state.ml_pipeline.metrics,
        "search_index": app.state.search_engine.get_stats(),
    }


@app.get("/api/analytics/custom")
async def get_custom_analytics(
    x_dim: str = Query(default="branch"),
    y_metric: str = Query(default="placement_rate"),
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    status: str = Query(default="All"),
) -> dict[str, object]:
    """Return user-configured chart data for the Custom Dashboard Builder."""
    _ensure_bootstrapped()
    try:
        return compute_custom_chart(
            x_dim=x_dim,
            y_metric=y_metric,
            db_path=app.state.db_path,
            branch=branch,
            college_tier=college_tier,
            status=status,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
async def predict_placement(payload: PredictRequest) -> dict[str, object]:
    """Predict candidate placement probability AND estimated salary_lpa."""
    _ensure_bootstrapped()
    raw = {k: v for k, v in payload.model_dump().items() if v is not None}
    return app.state.ml_pipeline.predict(raw)


@app.post("/api/skill-gap")
async def skill_gap_analysis(payload: SkillGapRequest) -> dict[str, object]:
    """Analyze candidate readiness and skill deficits against placed benchmarks."""
    _ensure_bootstrapped()
    return analyze_skill_gap(payload.model_dump(), db_path=app.state.db_path)


@app.get("/api/search")
async def search_records(
    q: str = Query(default="", description="Search query string"),
    filter_stopwords: bool = Query(default=False, description="Remove common English stopwords"),
    limit: int = Query(default=10, ge=1, le=50),
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    status: str = Query(default="All"),
) -> dict[str, object]:
    """Run TF-IDF and Simple Keyword Match side-by-side with optional attribute filters."""
    _ensure_bootstrapped()
    engine: MiniSearchEngine = app.state.search_engine
    out = engine.search_compare(
        query=q,
        top_k=limit,
        filter_stopwords=filter_stopwords,
        branch=branch,
        college_tier=college_tier,
        status=status,
    )
    if q.strip():
        append_system_log(
            "search",
            "search_query",
            f"Query '{q.strip()}' ({branch}/{college_tier}/{status}) -> {out['tfidf']['total_hits']} TF-IDF hits",
            db_path=app.state.db_path,
        )
    return out


@app.post("/api/sql")
async def run_readonly_sql(payload: SQLRequest) -> dict[str, object]:
    """Execute a validated read-only SQL SELECT/WITH query against campus_placements.db."""
    _ensure_bootstrapped()
    try:
        return execute_readonly_sql(payload.query, db_path=app.state.db_path)
    except UnsafeSQLError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reindex")
async def rebuild_search_index() -> dict[str, object]:
    """Rebuild the in-memory inverted index cleanly from SQLite."""
    _ensure_bootstrapped()
    engine: MiniSearchEngine = app.state.search_engine
    stats = engine.build_from_db(db_path=app.state.db_path)
    append_system_log(
        "search",
        "reindex",
        f"Rebuilt inverted index: {stats['total_docs']} docs, {stats['unique_terms']} terms",
        db_path=app.state.db_path,
    )
    return {"status": "reindexed", "index_stats": stats}


@app.post("/api/dataset/preview")
async def preview_dataset(file: UploadFile = File(...)) -> dict[str, object]:
    """Preview an uploaded CSV file and suggest column mappings."""
    _ensure_bootstrapped()
    try:
        raw = await file.read()
        return preview_csv_upload(raw, filename=file.filename or "upload.csv")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dataset/import")
async def import_dataset(
    file: UploadFile = File(...),
    mapping: str | None = Form(default=None),
) -> dict[str, object]:
    """Validate and transactionally import an uploaded CSV as a new active dataset version."""
    _ensure_bootstrapped()
    try:
        parsed_mapping = json.loads(mapping) if mapping else None
        raw = await file.read()
        result = import_csv_dataset(
            raw,
            filename=file.filename or "upload.csv",
            mapping=parsed_mapping,
            db_path=app.state.db_path,
        )
        _refresh_models_and_index(app, app.state.db_path)
        return {
            **result,
            "ml_accuracy": app.state.ml_pipeline.metrics.get("accuracy"),
            "index_stats": app.state.search_engine.get_stats(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/dataset/versions")
async def get_dataset_versions() -> dict[str, object]:
    """List all stored dataset import versions."""
    _ensure_bootstrapped()
    return {"versions": list_versions(db_path=app.state.db_path)}


@app.post("/api/dataset/activate/{version_id}")
async def activate_dataset_version(version_id: int) -> dict[str, object]:
    """Activate a stored dataset version, retrain ML models, and rebuild search index."""
    _ensure_bootstrapped()
    try:
        ver = activate_version(version_id, db_path=app.state.db_path)
        _refresh_models_and_index(app, app.state.db_path)
        return {
            "status": "activated",
            "version": ver,
            "index_stats": app.state.search_engine.get_stats(),
            "ml_accuracy": app.state.ml_pipeline.metrics.get("accuracy"),
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/quality")
async def get_quality_audit() -> dict[str, object]:
    """Return rule-based data quality score, missing/duplicate audit, and IQR outliers."""
    _ensure_bootstrapped()
    return evaluate_active_db_quality(db_path=app.state.db_path)


@app.get("/api/quality/report")
async def download_quality_report(
    format: Literal["json", "csv"] = Query(default="csv"),
) -> Response:
    """Download the active dataset validation report in CSV or JSON."""
    _ensure_bootstrapped()
    report = evaluate_active_db_quality(db_path=app.state.db_path)
    append_system_log("export", "quality_report", f"Downloaded quality report ({format})", db_path=app.state.db_path)
    if format == "json":
        return Response(
            content=json.dumps(report, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="data_quality_report.json"'},
        )
    csv_text = format_quality_csv(report)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="data_quality_report.csv"'},
    )


@app.post("/api/ai/chat")
async def ai_chat(payload: AIChatRequest) -> dict[str, object]:
    """Interactive AI Assistant grounded in live placement telemetry (HF + local fallback)."""
    _ensure_bootstrapped()
    try:
        return run_ai_chat(
            message=payload.message,
            db_path=app.state.db_path,
            ml_pipeline=app.state.ml_pipeline,
            hf_token=payload.hf_token,
            hf_model=payload.hf_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agent/run")
async def agent_run(payload: AgentRunRequest) -> dict[str, object]:
    """Run the Agentic AI Workspace with structured tool calls and execution trace."""
    _ensure_bootstrapped()
    try:
        return run_agent_workflow(
            goal=payload.goal,
            db_path=app.state.db_path,
            ml_pipeline=app.state.ml_pipeline,
            search_engine=app.state.search_engine,
            candidate_override=payload.candidate,
            sql_override=payload.sql_query,
            hf_token=payload.hf_token,
            hf_model=payload.hf_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/logs")
async def system_logs(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, object]:
    """Return recent system audit logs."""
    _ensure_bootstrapped()
    return {"logs": get_system_logs(limit=limit, db_path=app.state.db_path)}


@app.get("/api/export/{fmt}")
async def export_analytics_report(
    fmt: Literal["csv", "xlsx", "pdf"],
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    status: str = Query(default="All"),
) -> Response:
    """Download filtered placement analytics and ML evaluation report as CSV, XLSX, or PDF."""
    _ensure_bootstrapped()
    analytics = compute_sql_analytics(
        db_path=app.state.db_path,
        branch=branch,
        college_tier=college_tier,
        status=status,
    )
    ml_metrics = app.state.ml_pipeline.metrics
    append_system_log(
        "export",
        f"export_{fmt}",
        f"Exported {fmt.upper()} report (branch={branch}, tier={college_tier}, status={status})",
        db_path=app.state.db_path,
    )

    if fmt == "csv":
        return Response(
            content=build_csv_report(analytics, ml_metrics),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="campus_placement_report.csv"'},
        )
    if fmt == "xlsx":
        return Response(
            content=build_xlsx_report(analytics, ml_metrics),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": 'attachment; filename="campus_placement_report.xlsx"'},
        )
    return Response(
        content=build_pdf_report(analytics, ml_metrics),
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="campus_placement_report.pdf"'},
    )
