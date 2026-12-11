"""Hugging Face AI Assistant & Agentic AI Workspace with deterministic local fallback (Module 6)."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from analytics_ml import (
    PlacementMLPipeline,
    UnsafeSQLError,
    analyze_skill_gap,
    compute_sql_analytics,
    execute_readonly_sql,
)
from data_quality import evaluate_active_db_quality
from data_setup import DB_PATH, append_system_log
from search_engine import MiniSearchEngine

DEFAULT_HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")


def _call_huggingface_chat(
    messages: list[dict[str, str]],
    hf_token: str | None = None,
    hf_model: str | None = None,
) -> tuple[str | None, str, str | None]:
    """Attempt Hugging Face Inference API call; return (reply, model_used, error_reason)."""
    token = (hf_token or os.environ.get("HF_API_TOKEN") or "").strip()
    model = (hf_model or DEFAULT_HF_MODEL).strip()
    if not token:
        return None, model, "HF_API_TOKEN not configured"

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    endpoints = [
        (
            "https://router.huggingface.co/v1/chat/completions",
            {"model": model, "messages": messages, "max_tokens": 450, "temperature": 0.2},
            "openai_chat",
        ),
        (
            f"https://api-inference.huggingface.co/models/{model}",
            {"inputs": "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"},
            "hf_text",
        ),
    ]

    for url, payload, kind in endpoints:
        try:
            with httpx.Client(timeout=12.0) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                continue
            data = resp.json()
            if kind == "openai_chat" and isinstance(data, dict) and data.get("choices"):
                content = data["choices"][0]["message"]["content"].strip()
                if content:
                    return content, model, None
            if kind == "hf_text" and isinstance(data, list) and data and "generated_text" in data[0]:
                text = str(data[0]["generated_text"]).split("ASSISTANT:")[-1].strip()
                if text:
                    return text, model, None
        except Exception as exc:
            last_err = str(exc)
            continue

    return None, model, locals().get("last_err", "Hugging Face endpoint unavailable")


def _local_analytics_answer(
    message: str,
    analytics: dict[str, Any],
    ml_metrics: dict[str, Any],
) -> str:
    """Deterministic grounded answer using live SQLite analytics & ML metrics."""
    q = message.lower()
    s = analytics.get("summary", {})
    by_branch = analytics.get("by_branch", [])
    by_tier = analytics.get("by_tier", [])
    top_companies = analytics.get("top_companies", [])
    sal_reg = ml_metrics.get("salary_regression", {})

    parts: list[str] = []
    if any(k in q for k in ("branch", "cse", "it", "ece", "eee", "mech", "civil")):
        top_b = by_branch[0] if by_branch else {}
        summary_b = ", ".join(f"{b['label']}: {b['placement_rate']}% ({b['avg_salary_lpa']} LPA)" for b in by_branch[:4])
        parts.append(f"Branch placement breakdown: {summary_b}. Highest rate is {top_b.get('label', 'N/A')} at {top_b.get('placement_rate', 0)}%.")
    if any(k in q for k in ("tier", "college")):
        summary_t = ", ".join(f"{t['label']}: {t['placement_rate']}% ({t['avg_salary_lpa']} LPA)" for t in by_tier)
        parts.append(f"College tier breakdown: {summary_t}.")
    if any(k in q for k in ("company", "recruiter", "hire", "top")):
        top_c = ", ".join(f"{c['company']} ({c['hires']} hires, {c['avg_salary_lpa']} LPA)" for c in top_companies[:5])
        parts.append(f"Top recruiting companies: {top_c}.")
    if any(k in q for k in ("model", "accuracy", "ml", "r2", "regression", "predict", "mae", "rmse")):
        parts.append(
            f"ML Performance — Classifier: {ml_metrics.get('primary_model')} accuracy {ml_metrics.get('accuracy')}% "
            f"(Logistic baseline {ml_metrics.get('baseline_accuracy')}%); "
            f"Salary Regressor ({sal_reg.get('model')}): R²={sal_reg.get('r2')}, "
            f"MAE={sal_reg.get('mae_lpa')} LPA, RMSE={sal_reg.get('rmse_lpa')} LPA."
        )
    if not parts:
        parts.append(
            f"Active dataset has {s.get('total_students', 0)} students with {s.get('placed_count', 0)} placed "
            f"({s.get('placement_rate', 0)}% placement rate). Average CGPA is {s.get('avg_cgpa', 0)}, "
            f"average Coding Score is {s.get('avg_coding_score', 0)}, and average placed package is "
            f"{s.get('avg_salary_lpa', 0)} LPA. ML Classifier accuracy is {ml_metrics.get('accuracy', 0)}% "
            f"(Salary R²={sal_reg.get('r2', 0)})."
        )
    return " ".join(parts)


def run_ai_chat(
    message: str,
    db_path: Path | str,
    ml_pipeline: PlacementMLPipeline,
    hf_token: str | None = None,
    hf_model: str | None = None,
) -> dict[str, Any]:
    """Handle an AI Assistant chat query using Hugging Face or deterministic local fallback."""
    cleaned = (message or "").strip()
    if not cleaned:
        raise ValueError("Chat message cannot be empty.")

    analytics = compute_sql_analytics(db_path=db_path)
    ml_metrics = ml_pipeline.metrics
    s = analytics.get("summary", {})
    sal_reg = ml_metrics.get("salary_regression", {})

    context_blob = (
        f"Dataset: {s.get('total_students')} students, {s.get('placed_count')} placed ({s.get('placement_rate')}%), "
        f"Avg CGPA={s.get('avg_cgpa')}, Avg Coding={s.get('avg_coding_score')}, Avg Salary={s.get('avg_salary_lpa')} LPA. "
        f"Branches: {analytics.get('by_branch')}. Tiers: {analytics.get('by_tier')}. "
        f"ML Classifier Accuracy={ml_metrics.get('accuracy')}%, Salary Regression R2={sal_reg.get('r2')}, MAE={sal_reg.get('mae_lpa')} LPA."
    )
    messages = [
        {
            "role": "system",
            "content": "You are CampusPlacementAI, an analytical assistant. Answer concisely using ONLY the live telemetry provided:\n"
            + context_blob,
        },
        {"role": "user", "content": cleaned},
    ]

    hf_reply, model_used, fallback_reason = _call_huggingface_chat(
        messages, hf_token=hf_token, hf_model=hf_model
    )
    if hf_reply:
        provider = "huggingface"
        reply = hf_reply
    else:
        provider = "local_fallback"
        reply = _local_analytics_answer(cleaned, analytics, ml_metrics)

    append_system_log(
        "ai_chat",
        "chat_query",
        f"AI Chat ({provider}, model={model_used}) answered: {cleaned[:80]}",
        db_path=db_path,
    )
    return {
        "provider": provider,
        "model": model_used if provider == "huggingface" else "local-analytical-fallback",
        "fallback_reason": None if provider == "huggingface" else fallback_reason,
        "reply": reply,
        "context_summary": {
            "total_students": s.get("total_students"),
            "placement_rate": s.get("placement_rate"),
            "avg_salary_lpa": s.get("avg_salary_lpa"),
        },
    }


def _extract_candidate_from_text(goal: str) -> dict[str, Any]:
    """Extract numeric candidate parameters from natural language if present."""
    cgpa_m = re.search(r"cgpa\s*[:=]?\s*(\d+(?:\.\d+)?)", goal, re.I)
    coding_m = re.search(r"coding(?:\s*score)?\s*[:=]?\s*(\d+(?:\.\d+)?)", goal, re.I)
    comm_m = re.search(r"communication(?:\s*score)?\s*[:=]?\s*(\d+(?:\.\d+)?)", goal, re.I)
    apt_m = re.search(r"aptitude(?:\s*score)?\s*[:=]?\s*(\d+(?:\.\d+)?)", goal, re.I)

    branch = "CSE"
    for b in ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"]:
        if re.search(rf"\b{b}\b", goal, re.I):
            branch = b
            break

    tier = "Tier 2"
    for t in ["Tier 1", "Tier 2", "Tier 3"]:
        if t.lower() in goal.lower():
            tier = t
            break

    return {
        "cgpa": float(cgpa_m.group(1)) if cgpa_m else 7.6,
        "coding_score": float(coding_m.group(1)) if coding_m else 72.0,
        "communication_score": float(comm_m.group(1)) if comm_m else 70.0,
        "aptitude_score": float(apt_m.group(1)) if apt_m else 74.0,
        "resume_score": 72.0,
        "backlogs": 0,
        "internships": 1,
        "projects": 3,
        "branch": branch,
        "college_tier": tier,
        "job_role": "Software Engineer",
        "skills": "Python, SQL",
    }


def run_agent_workflow(
    goal: str,
    db_path: Path | str,
    ml_pipeline: PlacementMLPipeline,
    search_engine: MiniSearchEngine,
    candidate_override: dict[str, Any] | None = None,
    sql_override: str | None = None,
    hf_token: str | None = None,
    hf_model: str | None = None,
) -> dict[str, Any]:
    """Execute a multi-tool Agentic AI workflow with validation and step-by-step trace logs."""
    cleaned_goal = (goal or "").strip()
    if len(cleaned_goal) < 3:
        raise ValueError("Agent goal must be at least 3 characters.")

    trace: list[dict[str, Any]] = []
    findings: list[str] = []
    goal_lower = cleaned_goal.lower()

    def _run_tool(step_num: int, tool_name: str, tool_input: dict[str, Any], fn: Any) -> Any:
        t0 = time.perf_counter()
        try:
            out, summary = fn()
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append(
                {
                    "step": step_num,
                    "tool": tool_name,
                    "status": "ok",
                    "input": tool_input,
                    "output_summary": summary,
                    "duration_ms": dur,
                }
            )
            return out
        except Exception as exc:
            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            trace.append(
                {
                    "step": step_num,
                    "tool": tool_name,
                    "status": "blocked" if isinstance(exc, UnsafeSQLError) else "error",
                    "input": tool_input,
                    "output_summary": str(exc),
                    "duration_ms": dur,
                }
            )
            return None

    step = 1

    # Tool 1: Always gather placement stats scoped by branch/tier if mentioned
    cand_parsed = _extract_candidate_from_text(cleaned_goal)
    if candidate_override:
        cand_parsed.update(candidate_override)

    branch_filter = cand_parsed["branch"] if any(b.lower() in goal_lower for b in ["cse", "it", "ece", "eee", "mech", "civil"]) else "All"
    tier_filter = cand_parsed["college_tier"] if any(t in goal_lower for t in ["tier 1", "tier 2", "tier 3"]) else "All"

    def _tool_stats() -> tuple[dict[str, Any], str]:
        res = compute_sql_analytics(db_path=db_path, branch=branch_filter, college_tier=tier_filter)
        s = res["summary"]
        return res, f"{s.get('total_students')} students, {s.get('placement_rate')}% placed, avg {s.get('avg_salary_lpa')} LPA"

    stats_out = _run_tool(
        step,
        "query_placement_stats",
        {"branch": branch_filter, "college_tier": tier_filter},
        _tool_stats,
    )
    step += 1
    if stats_out:
        s = stats_out["summary"]
        findings.append(
            f"Placement stats (branch={branch_filter}, tier={tier_filter}): {s.get('placed_count')}/{s.get('total_students')} placed "
            f"({s.get('placement_rate')}%), avg CGPA {s.get('avg_cgpa')}, avg CTC {s.get('avg_salary_lpa')} LPA."
        )

    # Tool 2: Read-only SQL tool when SQL / query / top / company / quality mentioned or sql_override passed
    if sql_override or any(k in goal_lower for k in ("sql", "select", "company", "companies", "top", "salary")):
        sql_query = sql_override or (
            "SELECT p.company_name, COUNT(*) AS hires, ROUND(AVG(p.salary_lpa), 2) AS avg_lpa "
            "FROM placements p WHERE p.placed = 1 GROUP BY p.company_name ORDER BY hires DESC LIMIT 5;"
        )

        def _tool_sql() -> tuple[dict[str, Any], str]:
            res = execute_readonly_sql(sql_query, db_path=db_path)
            return res, f"Returned {res['row_count']} row(s): {res['rows'][:2]}"

        sql_out = _run_tool(step, "run_readonly_sql", {"query": sql_query}, _tool_sql)
        step += 1
        if sql_out and sql_out["rows"]:
            findings.append(f"SQL query top results: {sql_out['rows'][:3]}.")

    # Tool 3: Search candidates via DSA inverted index
    if any(k in goal_lower for k in ("search", "find", "candidate", "python", "java", "sql", "aws", "react", "ml")):
        def _tool_search() -> tuple[dict[str, Any], str]:
            res = search_engine.search_compare(
                query=cleaned_goal,
                top_k=5,
                filter_stopwords=True,
                branch=branch_filter,
                college_tier=tier_filter,
            )
            hits = res["tfidf"]["total_hits"]
            top_titles = [r["title"] for r in res["tfidf"]["results"][:2]]
            return res, f"{hits} TF-IDF hits; top: {top_titles}"

        search_out = _run_tool(
            step,
            "search_candidates",
            {"query": cleaned_goal, "branch": branch_filter, "college_tier": tier_filter},
            _tool_search,
        )
        step += 1
        if search_out and search_out["tfidf"]["results"]:
            top_r = search_out["tfidf"]["results"][0]
            findings.append(f"Top matching candidate via TF-IDF: {top_r['title']} (score {top_r['score']}).")

    # Tool 4: Predict candidate outcome + salary
    if candidate_override or any(k in goal_lower for k in ("predict", "chance", "cgpa", "coding", "salary", "package", "profile")):
        def _tool_predict() -> tuple[dict[str, Any], str]:
            res = ml_pipeline.predict(cand_parsed)
            return res, f"{res['status']} ({res['probability']}%), est {res['predicted_salary_lpa']} LPA"

        pred_out = _run_tool(step, "predict_candidate", cand_parsed, _tool_predict)
        step += 1
        if pred_out:
            findings.append(
                f"ML Prediction: {pred_out['status']} with {pred_out['probability']}% probability; "
                f"estimated salary {pred_out['predicted_salary_lpa']} LPA (range {pred_out['salary_range_lpa'][0]}–{pred_out['salary_range_lpa'][1]} LPA)."
            )

    # Tool 5: Skill gap analysis or quality check
    if candidate_override or any(k in goal_lower for k in ("gap", "skill", "improve", "readiness", "cgpa", "coding")):
        def _tool_gap() -> tuple[dict[str, Any], str]:
            res = analyze_skill_gap(cand_parsed, db_path=db_path)
            return res, f"Readiness {res['readiness_score']}/100, missing skills: {res['missing_skills']}"

        gap_out = _run_tool(step, "analyze_skill_gap", cand_parsed, _tool_gap)
        step += 1
        if gap_out:
            top_actions = [a["recommendation"] for a in gap_out["prioritized_actions"][:2]]
            findings.append(
                f"Skill Gap Readiness: {gap_out['readiness_score']}/100 vs {gap_out['benchmark_scope']}. "
                + (f"Priority actions: {' '.join(top_actions)}" if top_actions else "All benchmark metrics met.")
            )

    if "quality" in goal_lower or "outlier" in goal_lower or "iqr" in goal_lower:
        def _tool_quality() -> tuple[dict[str, Any], str]:
            q = evaluate_active_db_quality(db_path=db_path)
            return q, f"Quality Score {q['quality_score']}/100 ({q['grade']}), {len(q['warnings'])} warnings"

        q_out = _run_tool(step, "inspect_data_quality", {}, _tool_quality)
        if q_out:
            findings.append(f"Data Quality Score: {q_out['quality_score']}/100 ({q_out['grade']}).")

    # Optional HF synthesis over tool trace
    local_final = "\n".join(f"- {item}" for item in findings) if findings else "Agent completed with no findings."
    hf_reply, model_used, fallback_reason = _call_huggingface_chat(
        [
            {
                "role": "system",
                "content": "Synthesize a concise actionable summary from these verified tool outputs:\n" + local_final,
            },
            {"role": "user", "content": cleaned_goal},
        ],
        hf_token=hf_token,
        hf_model=hf_model,
    )

    provider = "huggingface" if hf_reply else "local_fallback"
    final_answer = hf_reply or local_final

    append_system_log(
        "agent",
        "agent_run",
        f"Agent ({provider}, {len(trace)} steps) executed goal: {cleaned_goal[:80]}",
        db_path=db_path,
    )
    return {
        "goal": cleaned_goal,
        "provider": provider,
        "model": model_used if provider == "huggingface" else "deterministic-agent-planner",
        "fallback_reason": None if provider == "huggingface" else fallback_reason,
        "trace": trace,
        "final_answer": final_answer,
    }
