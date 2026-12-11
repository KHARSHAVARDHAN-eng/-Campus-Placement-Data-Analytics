"""Relational database schema, 9,000-row 21-column seeding, and CSV versioning (Module 1)."""

from __future__ import annotations

import io
import json
import math
import random
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "campus_placements.db"
CSV_PATH = BASE_DIR / "Placement_Data_Full_Class.csv"

CANONICAL_COLUMNS: list[str] = [
    "student_id",
    "gender",
    "branch",
    "college_tier",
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
    "workex",
    "specialisation",
    "skills_list",
    "company_type",
    "company_name",
    "job_role",
    "placed",
    "salary_lpa",
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "student_id": ["student_id", "id", "sl_no", "roll_no", "reg_no"],
    "gender": ["gender", "sex"],
    "branch": ["branch", "department", "degree_t", "stream"],
    "college_tier": ["college_tier", "tier", "institute_tier"],
    "cgpa": ["cgpa", "gpa", "degree_p"],
    "ssc_p": ["ssc_p", "tenth_pct", "ssc_pct"],
    "hsc_p": ["hsc_p", "twelfth_pct", "hsc_pct"],
    "coding_score": ["coding_score", "coding", "dsa_score"],
    "communication_score": ["communication_score", "communication", "comm_score"],
    "aptitude_score": ["aptitude_score", "aptitude", "etest_p"],
    "backlogs": ["backlogs", "active_backlogs", "arrears"],
    "resume_score": ["resume_score", "resume", "ats_score"],
    "internships": ["internships", "internship_count"],
    "projects": ["projects", "project_count"],
    "workex": ["workex", "work_experience", "experience"],
    "specialisation": ["specialisation", "specialization", "track"],
    "skills_list": ["skills_list", "skills", "skills_tag", "tech_stack"],
    "company_type": ["company_type", "employer_type"],
    "company_name": ["company_name", "company", "employer"],
    "job_role": ["job_role", "role", "role_title", "designation"],
    "placed": ["placed", "status", "placement_status", "is_placed"],
    "salary_lpa": ["salary_lpa", "ctc_lpa", "salary", "ctc", "package"],
}

ROLE_PROFILES: dict[str, dict[str, Any]] = {
    "Software Engineer": {
        "branches": ["CSE", "IT", "ECE"],
        "skills": ["Python", "Java", "DSA", "System Design", "SQL", "Git", "REST API"],
        "companies": {
            "Top Tech": ["Google", "Microsoft", "Amazon", "Atlassian"],
            "MNC": ["TCS Digital", "Infosys Specialist", "Accenture", "Capgemini"],
            "Mid-size": ["Zoho", "Freshworks", "BrowserStack"],
            "Startup": ["Razorpay", "CRED", "Zepto"],
        },
        "base_lpa": 8.2,
    },
    "Data Scientist": {
        "branches": ["CSE", "IT", "ECE"],
        "skills": ["Python", "Machine Learning", "Scikit-Learn", "SQL", "Statistics", "Pandas"],
        "companies": {
            "Top Tech": ["Amazon", "Microsoft", "Flipkart", "Uber"],
            "MNC": ["Deloitte", "EY GDS", "IBM"],
            "Mid-size": ["Mu Sigma", "Fractal Analytics", "Tiger Analytics"],
            "Startup": ["Swiggy", "Meesho", "Groww"],
        },
        "base_lpa": 9.4,
    },
    "Data Analyst": {
        "branches": ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"],
        "skills": ["SQL", "Python", "Excel", "Power BI", "Tableau", "Statistics"],
        "companies": {
            "Top Tech": ["Amazon", "Flipkart", "Walmart Global Tech"],
            "MNC": ["Deloitte", "KPMG", "Cognizant", "Wipro"],
            "Mid-size": ["LatentView", "ZS Associates"],
            "Startup": ["Razorpay", "Postman", "PhonePe"],
        },
        "base_lpa": 6.2,
    },
    "Web Developer": {
        "branches": ["CSE", "IT", "ECE", "EEE"],
        "skills": ["JavaScript", "TypeScript", "React", "Node.js", "HTML/CSS", "PostgreSQL"],
        "companies": {
            "Top Tech": ["Atlassian", "Adobe", "Flipkart"],
            "MNC": ["TCS", "Wipro", "Cognizant", "Capgemini"],
            "Mid-size": ["Zoho", "Chargebee", "Freshworks"],
            "Startup": ["Zerodha", "Hasura", "Postman"],
        },
        "base_lpa": 6.8,
    },
    "ML Engineer": {
        "branches": ["CSE", "IT"],
        "skills": ["Python", "PyTorch", "Scikit-Learn", "FastAPI", "Docker", "MLOps"],
        "companies": {
            "Top Tech": ["NVIDIA", "Amazon", "Microsoft", "Adobe"],
            "MNC": ["Infosys Specialist", "IBM", "Accenture"],
            "Mid-size": ["Haptik", "Yellow.ai"],
            "Startup": ["Sarvam AI", "Krutrim", "Observe.AI"],
        },
        "base_lpa": 10.5,
    },
    "Cloud Engineer": {
        "branches": ["CSE", "IT", "ECE", "EEE"],
        "skills": ["AWS", "Docker", "Kubernetes", "Linux", "Terraform", "CI/CD", "Python"],
        "companies": {
            "Top Tech": ["Amazon AWS", "Microsoft", "Oracle"],
            "MNC": ["Accenture", "TCS", "HCLTech", "IBM"],
            "Mid-size": ["Druva", "Nutanix"],
            "Startup": ["Harness", "InfraCloud"],
        },
        "base_lpa": 7.6,
    },
    "Business Analyst": {
        "branches": ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"],
        "skills": ["SQL", "Excel", "Power BI", "Tableau", "Communication", "Product Metrics"],
        "companies": {
            "Top Tech": ["Amazon", "Flipkart", "PayPal"],
            "MNC": ["Deloitte", "KPMG", "PwC", "Goldman Sachs"],
            "Mid-size": ["ZS Associates", "EXL Service"],
            "Startup": ["CRED", "Urban Company", "Nykaa"],
        },
        "base_lpa": 6.5,
    },
    "QA Automation Engineer": {
        "branches": ["CSE", "IT", "ECE", "EEE", "MECH"],
        "skills": ["Python", "Selenium", "Pytest", "API Testing", "SQL", "Git"],
        "companies": {
            "Top Tech": ["Microsoft", "Adobe"],
            "MNC": ["Capgemini", "TCS", "Cognizant", "Wipro"],
            "Mid-size": ["BrowserStack", "LambdaTest"],
            "Startup": ["Meesho", "Spinny"],
        },
        "base_lpa": 5.4,
    },
}

BRANCH_TO_DEGREE_T = {
    "CSE": "Sci&Tech",
    "IT": "Sci&Tech",
    "ECE": "Sci&Tech",
    "EEE": "Sci&Tech",
    "MECH": "Others",
    "CIVIL": "Others",
}


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Create a SQLite connection with foreign keys enabled."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create normalized 21-column placement schema, versioning, and audit tables."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS students (
            sl_no INTEGER PRIMARY KEY,
            student_id TEXT NOT NULL UNIQUE,
            gender TEXT NOT NULL CHECK(gender IN ('M', 'F')),
            branch TEXT NOT NULL,
            college_tier TEXT NOT NULL,
            cgpa REAL NOT NULL,
            ssc_p REAL NOT NULL,
            ssc_b TEXT NOT NULL,
            hsc_p REAL NOT NULL,
            hsc_b TEXT NOT NULL,
            hsc_s TEXT NOT NULL,
            degree_p REAL NOT NULL,
            degree_t TEXT NOT NULL,
            coding_score REAL NOT NULL,
            communication_score REAL NOT NULL,
            aptitude_score REAL NOT NULL,
            backlogs INTEGER NOT NULL,
            resume_score REAL NOT NULL,
            internships INTEGER NOT NULL,
            projects INTEGER NOT NULL,
            workex TEXT NOT NULL CHECK(workex IN ('Yes', 'No')),
            etest_p REAL NOT NULL,
            specialisation TEXT NOT NULL,
            mba_p REAL NOT NULL,
            skills_list TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS placements (
            placement_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sl_no INTEGER NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('Placed', 'Not Placed')),
            placed INTEGER NOT NULL CHECK(placed IN (0, 1)),
            salary REAL,
            salary_lpa REAL,
            company TEXT,
            company_name TEXT,
            company_type TEXT,
            role_title TEXT,
            job_role TEXT,
            FOREIGN KEY (sl_no) REFERENCES students(sl_no) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS student_documents (
            doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sl_no INTEGER NOT NULL UNIQUE,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            skills_tag TEXT NOT NULL,
            company_tag TEXT,
            FOREIGN KEY (sl_no) REFERENCES students(sl_no) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS import_versions (
            version_id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            col_count INTEGER NOT NULL,
            quality_score REAL NOT NULL,
            created_at TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS version_snapshots (
            version_id INTEGER PRIMARY KEY,
            payload_zlib BLOB NOT NULL,
            FOREIGN KEY (version_id) REFERENCES import_versions(version_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS system_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            category TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'info'
        );

        CREATE INDEX IF NOT EXISTS idx_students_branch ON students(branch);
        CREATE INDEX IF NOT EXISTS idx_students_tier ON students(college_tier);
        CREATE INDEX IF NOT EXISTS idx_students_degree_t ON students(degree_t);
        CREATE INDEX IF NOT EXISTS idx_students_workex ON students(workex);
        CREATE INDEX IF NOT EXISTS idx_placements_sl_no ON placements(sl_no);
        CREATE INDEX IF NOT EXISTS idx_placements_status ON placements(status);
        CREATE INDEX IF NOT EXISTS idx_placements_company_type ON placements(company_type);
        CREATE INDEX IF NOT EXISTS idx_placements_job_role ON placements(job_role);
        CREATE INDEX IF NOT EXISTS idx_docs_sl_no ON student_documents(sl_no);
        CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON system_logs(timestamp DESC);
        """
    )


def _schema_needs_upgrade(conn: sqlite3.Connection) -> bool:
    """Return True when an older DB lacks the 21-column schema or versioning tables."""
    tables = {
        r[0]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if not {"students", "placements", "student_documents", "import_versions", "version_snapshots"} <= tables:
        return True
    student_cols = {r[1] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
    required = {"student_id", "branch", "college_tier", "cgpa", "coding_score", "skills_list"}
    return not required <= student_cols


def _generate_synthetic_records(count: int = 9000, seed: int = 42) -> list[dict[str, Any]]:
    """Generate 9,000 deterministic, realistic 21+ column campus placement records."""
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []

    branches = ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"]
    branch_weights = [0.32, 0.20, 0.18, 0.12, 0.11, 0.07]
    tiers = ["Tier 1", "Tier 2", "Tier 3"]
    tier_weights = [0.22, 0.48, 0.30]
    all_roles = list(ROLE_PROFILES.keys())

    for idx in range(1, count + 1):
        student_id = f"STU{idx:05d}"
        gender = "M" if rng.random() < 0.61 else "F"
        branch = rng.choices(branches, weights=branch_weights)[0]
        college_tier = rng.choices(tiers, weights=tier_weights)[0]

        tier_bonus = 0.45 if college_tier == "Tier 1" else (0.15 if college_tier == "Tier 2" else -0.15)
        tech_bonus = 0.25 if branch in {"CSE", "IT"} else (0.05 if branch == "ECE" else -0.15)
        latent = rng.gauss(0.0, 1.0)

        cgpa = round(min(9.95, max(4.8, 7.35 + latent * 0.85 + tier_bonus * 0.4 + rng.gauss(0, 0.35))), 2)
        ssc_p = round(min(98.0, max(45.0, 72.0 + latent * 9.0 + rng.gauss(0, 4.5))), 2)
        hsc_p = round(min(98.0, max(44.0, 70.5 + latent * 9.2 + rng.gauss(0, 4.8))), 2)
        coding_score = round(
            min(99.0, max(18.0, 62.0 + latent * 13.5 + tech_bonus * 16.0 + rng.gauss(0, 7.0))),
            2,
        )
        communication_score = round(
            min(99.0, max(25.0, 66.0 + latent * 10.5 + tier_bonus * 8.0 + rng.gauss(0, 7.5))),
            2,
        )
        aptitude_score = round(
            min(99.0, max(24.0, 67.0 + latent * 11.0 + rng.gauss(0, 7.2))),
            2,
        )
        resume_score = round(
            min(99.0, max(32.0, 65.0 + latent * 10.0 + tier_bonus * 6.0 + rng.gauss(0, 6.5))),
            2,
        )
        # Keep realistic backlog distribution plus occasional high-backlog IQR outliers
        if rng.random() < 0.02:
            backlogs = rng.choice([4, 5, 6])
        else:
            backlogs = max(0, int(round(rng.expovariate(1.9) - 0.35 - latent * 0.35)))
            backlogs = min(backlogs, 3)

        internships = max(0, min(4, int(round(1.1 + latent * 0.7 + tier_bonus * 0.6 + rng.gauss(0, 0.6)))))
        projects = max(1, min(7, int(round(2.8 + latent * 1.1 + tech_bonus * 0.8 + rng.gauss(0, 0.8)))))
        workex = "Yes" if (internships >= 2 or rng.random() < 0.22) else "No"
        specialisation = "Mkt&Fin" if (branch in {"CSE", "IT", "ECE"} or rng.random() < 0.52) else "Mkt&HR"

        # Choose target role aligned with branch
        eligible_roles = [r for r, p in ROLE_PROFILES.items() if branch in p["branches"]]
        target_role = rng.choice(eligible_roles or all_roles)
        role_cfg = ROLE_PROFILES[target_role]

        skill_pool = list(role_cfg["skills"])
        rng.shuffle(skill_pool)
        n_skills = rng.randint(3, min(5, len(skill_pool)))
        skills_list = ", ".join(skill_pool[:n_skills])

        # Placement propensity score (calibrated near ~70-73% placement rate)
        logit = (
            -9.85
            + 0.52 * cgpa
            + 0.032 * coding_score
            + 0.022 * communication_score
            + 0.020 * aptitude_score
            + 0.018 * resume_score
            + 0.42 * internships
            + 0.16 * projects
            - 0.78 * backlogs
            + (0.55 if college_tier == "Tier 1" else (0.15 if college_tier == "Tier 2" else -0.20))
            + (0.40 if workex == "Yes" else 0.0)
            + rng.gauss(0, 0.65)
        )
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
        placed = 1 if rng.random() < prob else 0

        if placed:
            merit_idx = (cgpa / 10.0) * 0.45 + (coding_score / 100.0) * 0.40 + (internships / 4.0) * 0.15
            if college_tier == "Tier 1" or merit_idx >= 0.78:
                ctype_weights = [0.42, 0.28, 0.16, 0.14]
            elif college_tier == "Tier 2":
                ctype_weights = [0.16, 0.44, 0.24, 0.16]
            else:
                ctype_weights = [0.06, 0.48, 0.30, 0.16]

            company_type = rng.choices(["Top Tech", "MNC", "Mid-size", "Startup"], weights=ctype_weights)[0]
            company_name = rng.choice(role_cfg["companies"][company_type])

            type_mult = {"Top Tech": 1.38, "Startup": 1.12, "Mid-size": 1.02, "MNC": 0.88}[company_type]
            tier_mult = {"Tier 1": 1.28, "Tier 2": 1.0, "Tier 3": 0.82}[college_tier]
            merit_factor = 0.55 + (cgpa / 10.0) * 0.38 + (coding_score / 100.0) * 0.32 + internships * 0.06
            noise = rng.uniform(0.93, 1.07)
            salary_lpa = round(max(3.0, role_cfg["base_lpa"] * type_mult * tier_mult * merit_factor * noise), 2)
            # Small fraction of elite Top Tech offers (natural IQR high outliers)
            if company_type == "Top Tech" and cgpa >= 8.8 and coding_score >= 85 and rng.random() < 0.08:
                salary_lpa = round(rng.uniform(24.0, 34.0), 2)
            job_role = target_role
        else:
            company_type = None
            company_name = None
            job_role = target_role
            salary_lpa = None

        records.append(
            {
                "sl_no": idx,
                "student_id": student_id,
                "gender": gender,
                "branch": branch,
                "college_tier": college_tier,
                "cgpa": cgpa,
                "ssc_p": ssc_p,
                "hsc_p": hsc_p,
                "coding_score": coding_score,
                "communication_score": communication_score,
                "aptitude_score": aptitude_score,
                "backlogs": backlogs,
                "resume_score": resume_score,
                "internships": internships,
                "projects": projects,
                "workex": workex,
                "specialisation": specialisation,
                "skills_list": skills_list,
                "company_type": company_type,
                "company_name": company_name,
                "job_role": job_role,
                "placed": placed,
                "salary_lpa": salary_lpa,
            }
        )
    return records


def _build_document_row(rec: dict[str, Any]) -> tuple[int, str, str, str, str]:
    """Construct rich searchable text document for the DSA inverted index."""
    sl_no = int(rec["sl_no"])
    sid = str(rec["student_id"])
    branch = str(rec["branch"])
    tier = str(rec["college_tier"])
    placed = int(rec["placed"]) == 1
    role = str(rec.get("job_role") or "Graduate")
    skills = str(rec.get("skills_list") or "")

    if placed:
        company = str(rec.get("company_name") or "Partner Company")
        ctype = str(rec.get("company_type") or "MNC")
        lpa = float(rec.get("salary_lpa") or 5.0)
        title = f"{sid} — {role} at {company} ({branch}, {tier})"
        content = (
            f"Candidate {sid} ({rec['gender']}) from {branch} ({tier}) with CGPA {rec['cgpa']:.2f}, "
            f"Coding {rec['coding_score']:.1f}, Communication {rec['communication_score']:.1f}, "
            f"Aptitude {rec['aptitude_score']:.1f}, Resume {rec['resume_score']:.1f}, "
            f"Internships {rec['internships']}, Projects {rec['projects']}, Backlogs {rec['backlogs']}. "
            f"Placed at {company} ({ctype}) as {role} with package {lpa:.2f} LPA. Skills: {skills}."
        )
        company_tag = company
    else:
        title = f"{sid} — {branch} ({tier}) Target: {role} (Unplaced)"
        content = (
            f"Candidate {sid} ({rec['gender']}) from {branch} ({tier}) with CGPA {rec['cgpa']:.2f}, "
            f"Coding {rec['coding_score']:.1f}, Communication {rec['communication_score']:.1f}, "
            f"Aptitude {rec['aptitude_score']:.1f}, Resume {rec['resume_score']:.1f}, "
            f"Internships {rec['internships']}, Projects {rec['projects']}, Backlogs {rec['backlogs']}. "
            f"Currently unplaced, targeting {role}. Skills: {skills}."
        )
        company_tag = "Unplaced"

    return (sl_no, title, content, skills, company_tag)


def _records_to_table_tuples(
    records: list[dict[str, Any]],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Convert normalized dicts into tuples for students, placements, and student_documents."""
    student_rows: list[tuple[Any, ...]] = []
    placement_rows: list[tuple[Any, ...]] = []
    doc_rows: list[tuple[Any, ...]] = []

    for idx, rec in enumerate(records, start=1):
        sl_no = int(rec.get("sl_no") or idx)
        rec["sl_no"] = sl_no
        branch = str(rec["branch"])
        degree_t = BRANCH_TO_DEGREE_T.get(branch, "Sci&Tech")
        hsc_s = "Science" if branch in {"CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"} else "Commerce"
        cgpa = float(rec["cgpa"])
        degree_p = round(min(100.0, cgpa * 10.0), 2)
        mba_p = round(min(95.0, max(45.0, 0.5 * degree_p + 0.35 * float(rec["communication_score"]) + 5.0)), 2)
        etest_p = float(rec["aptitude_score"])
        placed = int(rec["placed"])
        status = "Placed" if placed == 1 else "Not Placed"
        salary_lpa = float(rec["salary_lpa"]) if (placed == 1 and rec.get("salary_lpa") is not None) else None
        salary_inr = round(salary_lpa * 100000.0, 0) if salary_lpa is not None else None
        company_name = rec.get("company_name") if placed == 1 else None
        company_type = rec.get("company_type") if placed == 1 else None
        job_role = rec.get("job_role")

        student_rows.append(
            (
                sl_no,
                str(rec["student_id"]),
                str(rec["gender"]),
                branch,
                str(rec["college_tier"]),
                cgpa,
                float(rec["ssc_p"]),
                "Central",
                float(rec["hsc_p"]),
                "Others",
                hsc_s,
                degree_p,
                degree_t,
                float(rec["coding_score"]),
                float(rec["communication_score"]),
                float(rec["aptitude_score"]),
                int(rec["backlogs"]),
                float(rec["resume_score"]),
                int(rec["internships"]),
                int(rec["projects"]),
                str(rec["workex"]),
                etest_p,
                str(rec["specialisation"]),
                mba_p,
                str(rec["skills_list"]),
            )
        )
        placement_rows.append(
            (
                sl_no,
                status,
                placed,
                salary_inr,
                salary_lpa,
                company_name,
                company_name,
                company_type,
                job_role,
                job_role,
            )
        )
        doc_rows.append(_build_document_row(rec))

    return student_rows, placement_rows, doc_rows


def _write_active_rows(conn: sqlite3.Connection, records: list[dict[str, Any]]) -> None:
    """Replace active students, placements, and student_documents tables inside a transaction."""
    student_rows, placement_rows, doc_rows = _records_to_table_tuples(records)
    conn.execute("DELETE FROM student_documents;")
    conn.execute("DELETE FROM placements;")
    conn.execute("DELETE FROM students;")

    conn.executemany(
        """
        INSERT INTO students (
            sl_no, student_id, gender, branch, college_tier, cgpa,
            ssc_p, ssc_b, hsc_p, hsc_b, hsc_s, degree_p, degree_t,
            coding_score, communication_score, aptitude_score, backlogs,
            resume_score, internships, projects, workex, etest_p,
            specialisation, mba_p, skills_list
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        student_rows,
    )
    conn.executemany(
        """
        INSERT INTO placements (
            sl_no, status, placed, salary, salary_lpa,
            company, company_name, company_type, role_title, job_role
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        placement_rows,
    )
    conn.executemany(
        """
        INSERT INTO student_documents (sl_no, title, content, skills_tag, company_tag)
        VALUES (?, ?, ?, ?, ?)
        """,
        doc_rows,
    )


def _store_version_snapshot(
    conn: sqlite3.Connection,
    filename: str,
    records: list[dict[str, Any]],
    quality_score: float,
) -> int:
    """Record a new dataset version and save its compressed snapshot."""
    conn.execute("UPDATE import_versions SET is_active = 0;")
    now_iso = datetime.now(timezone.utc).isoformat()
    cur = conn.execute(
        """
        INSERT INTO import_versions (filename, row_count, col_count, quality_score, created_at, is_active)
        VALUES (?, ?, ?, ?, ?, 1)
        """,
        (filename, len(records), len(CANONICAL_COLUMNS), round(float(quality_score), 2), now_iso),
    )
    version_id = int(cur.lastrowid)
    compressed = zlib.compress(json.dumps(records).encode("utf-8"), level=6)
    conn.execute(
        "INSERT INTO version_snapshots (version_id, payload_zlib) VALUES (?, ?)",
        (version_id, compressed),
    )
    return version_id


def append_system_log(
    category: str,
    action: str,
    details: str,
    status: str = "info",
    db_path: Path | str = DB_PATH,
) -> None:
    """Persist an audit log entry in SQLite system_logs."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        _create_schema(conn)
        conn.execute(
            "INSERT INTO system_logs (timestamp, category, action, details, status) VALUES (?, ?, ?, ?, ?)",
            (now_iso, category, action, details, status),
        )
        conn.commit()


def get_system_logs(limit: int = 100, db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """Return recent system audit logs ordered newest first."""
    with get_connection(db_path) as conn:
        _create_schema(conn)
        rows = conn.execute(
            """
            SELECT log_id, timestamp, category, action, details, status
            FROM system_logs
            ORDER BY log_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def _load_kaggle_csv_as_21col(csv_path: Path) -> list[dict[str, Any]]:
    """Map legacy Kaggle Placement_Data_Full_Class.csv into the 21-column schema."""
    df = pd.read_csv(csv_path)
    return normalize_dataframe_to_records(df)


def _coerce_placed(val: Any) -> int:
    if pd.isna(val):
        return 0
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "placed"}:
        return 1
    return 0


def normalize_dataframe_to_records(
    df: pd.DataFrame,
    mapping: dict[str, str | None] | None = None,
) -> list[dict[str, Any]]:
    """Normalize an arbitrary DataFrame + column mapping into canonical 21-column records."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if mapping is None:
        mapping = suggest_column_mapping(list(df.columns))

    def _get_val(row: pd.Series, canonical: str, default: Any = None) -> Any:
        col = mapping.get(canonical)
        if col and col in row.index:
            val = row[col]
            if not pd.isna(val):
                return val
        return default

    rng = random.Random(42)
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, row in df.iterrows():
        raw_id = _get_val(row, "student_id")
        if raw_id is not None and str(raw_id).strip():
            student_id = str(raw_id).strip()
        else:
            student_id = f"STU{idx + 1:05d}"
        if student_id in seen_ids:
            student_id = f"{student_id}_{idx + 1}"
        seen_ids.add(student_id)

        gender_raw = str(_get_val(row, "gender", "M")).strip().upper()
        gender = "F" if gender_raw.startswith("F") else "M"

        raw_branch = str(_get_val(row, "branch", "CSE")).strip()
        branch_map = {"Sci&Tech": "CSE", "Comm&Mgmt": "IT", "Others": "MECH"}
        branch = branch_map.get(raw_branch, raw_branch or "CSE")

        college_tier = str(_get_val(row, "college_tier", rng.choice(["Tier 1", "Tier 2", "Tier 3"]))).strip()

        raw_cgpa = _get_val(row, "cgpa")
        if raw_cgpa is not None:
            cgpa_val = float(raw_cgpa)
            cgpa = round(cgpa_val / 10.0, 2) if cgpa_val > 10.5 else round(cgpa_val, 2)
        else:
            cgpa = 7.2

        ssc_p = round(float(_get_val(row, "ssc_p", min(95.0, cgpa * 10.0))), 2)
        hsc_p = round(float(_get_val(row, "hsc_p", min(95.0, cgpa * 9.8))), 2)
        coding_score = round(float(_get_val(row, "coding_score", min(98.0, cgpa * 9.2 + 5.0))), 2)
        communication_score = round(float(_get_val(row, "communication_score", 68.0)), 2)
        aptitude_score = round(float(_get_val(row, "aptitude_score", 70.0)), 2)
        backlogs = max(0, int(float(_get_val(row, "backlogs", 0))))
        resume_score = round(float(_get_val(row, "resume_score", 68.0)), 2)
        internships = max(0, int(float(_get_val(row, "internships", 1))))
        projects = max(0, int(float(_get_val(row, "projects", 2))))

        raw_workex = str(_get_val(row, "workex", "Yes" if internships >= 2 else "No")).strip().lower()
        workex = "Yes" if raw_workex in {"yes", "1", "true"} else "No"
        specialisation = str(_get_val(row, "specialisation", "Mkt&Fin")).strip() or "Mkt&Fin"

        placed = _coerce_placed(_get_val(row, "placed", 0))
        job_role = str(_get_val(row, "job_role", "Software Engineer")).strip() or "Software Engineer"
        role_skills = ROLE_PROFILES.get(job_role, ROLE_PROFILES["Software Engineer"])["skills"]
        skills_list = str(_get_val(row, "skills_list", ", ".join(role_skills[:4]))).strip()

        raw_sal = _get_val(row, "salary_lpa")
        if placed == 1 and raw_sal is not None:
            sal_num = float(raw_sal)
            salary_lpa = round(sal_num / 100000.0, 2) if sal_num > 100.0 else round(sal_num, 2)
        elif placed == 1:
            salary_lpa = 6.5
        else:
            salary_lpa = None

        company_name = str(_get_val(row, "company_name", "Partner Tech" if placed else "")).strip() or None
        company_type = str(_get_val(row, "company_type", "MNC" if placed else "")).strip() or None

        records.append(
            {
                "sl_no": idx + 1,
                "student_id": student_id,
                "gender": gender,
                "branch": branch,
                "college_tier": college_tier,
                "cgpa": cgpa,
                "ssc_p": ssc_p,
                "hsc_p": hsc_p,
                "coding_score": coding_score,
                "communication_score": communication_score,
                "aptitude_score": aptitude_score,
                "backlogs": backlogs,
                "resume_score": resume_score,
                "internships": internships,
                "projects": projects,
                "workex": workex,
                "specialisation": specialisation,
                "skills_list": skills_list,
                "company_type": company_type if placed else None,
                "company_name": company_name if placed else None,
                "job_role": job_role,
                "placed": placed,
                "salary_lpa": salary_lpa,
            }
        )
    return records


def suggest_column_mapping(detected_columns: list[str]) -> dict[str, str | None]:
    """Heuristically map uploaded CSV columns to canonical 21-column names."""
    lower_map = {col.strip().lower(): col.strip() for col in detected_columns}
    suggested: dict[str, str | None] = {}
    for canonical in CANONICAL_COLUMNS:
        match: str | None = None
        for alias in COLUMN_ALIASES.get(canonical, [canonical]):
            if alias.lower() in lower_map:
                match = lower_map[alias.lower()]
                break
        suggested[canonical] = match
    return suggested


def preview_csv_upload(csv_bytes: bytes, filename: str) -> dict[str, Any]:
    """Parse uploaded CSV bytes and return columns, sample rows, and suggested mapping."""
    if not csv_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    df = pd.read_csv(io.BytesIO(csv_bytes))
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError("Uploaded CSV contains no data rows.")
    detected_cols = list(df.columns)
    sample_df = df.head(5).where(pd.notnull(df.head(5)), None)
    return {
        "filename": filename,
        "row_count": int(len(df)),
        "col_count": int(len(detected_cols)),
        "detected_columns": detected_cols,
        "canonical_columns": CANONICAL_COLUMNS,
        "suggested_mapping": suggest_column_mapping(detected_cols),
        "sample_rows": sample_df.to_dict(orient="records"),
    }


def load_active_dataframe(db_path: Path | str = DB_PATH) -> pd.DataFrame:
    """Load the active 21-column dataset from SQLite as a pandas DataFrame."""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                s.sl_no, s.student_id, s.gender, s.branch, s.college_tier, s.cgpa,
                s.ssc_p, s.hsc_p, s.coding_score, s.communication_score, s.aptitude_score,
                s.backlogs, s.resume_score, s.internships, s.projects, s.workex,
                s.specialisation, s.skills_list, s.degree_t, s.degree_p, s.etest_p, s.mba_p,
                p.status, p.placed, p.company_type, p.company_name, p.job_role, p.salary_lpa, p.salary
            FROM students s
            JOIN placements p ON p.sl_no = s.sl_no
            ORDER BY s.sl_no ASC
            """,
            conn,
        )
    return df


def list_versions(db_path: Path | str = DB_PATH) -> list[dict[str, Any]]:
    """List all dataset import versions."""
    with get_connection(db_path) as conn:
        _create_schema(conn)
        rows = conn.execute(
            """
            SELECT version_id, filename, row_count, col_count, quality_score, created_at, is_active
            FROM import_versions
            ORDER BY version_id DESC
            """
        ).fetchall()
    return [
        {
            **dict(row),
            "is_active": bool(row["is_active"]),
        }
        for row in rows
    ]


def activate_version(version_id: int, db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Activate a previously stored dataset snapshot transactionally."""
    with get_connection(db_path) as conn:
        _create_schema(conn)
        snap = conn.execute(
            "SELECT payload_zlib FROM version_snapshots WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if not snap:
            raise ValueError(f"Dataset version {version_id} not found.")

        records = json.loads(zlib.decompress(snap["payload_zlib"]).decode("utf-8"))
        _write_active_rows(conn, records)
        conn.execute("UPDATE import_versions SET is_active = 0;")
        conn.execute("UPDATE import_versions SET is_active = 1 WHERE version_id = ?", (version_id,))
        conn.commit()

        ver = conn.execute(
            "SELECT version_id, filename, row_count, col_count, quality_score, created_at FROM import_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
    append_system_log(
        "dataset",
        "activate_version",
        f"Activated version #{version_id} ({ver['filename']}, {ver['row_count']} rows)",
        db_path=db_path,
    )
    return dict(ver)


def import_csv_dataset(
    csv_bytes: bytes,
    filename: str,
    mapping: dict[str, str | None] | None = None,
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Validate, normalize, and transactionally import a CSV as a new active dataset version."""
    from data_quality import evaluate_dataframe_quality

    if not csv_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    raw_df = pd.read_csv(io.BytesIO(csv_bytes))
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    if raw_df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    records = normalize_dataframe_to_records(raw_df, mapping=mapping)
    norm_df = pd.DataFrame(records)
    quality = evaluate_dataframe_quality(norm_df)
    if quality["blocking_errors"]:
        raise ValueError("Blocking validation errors: " + "; ".join(quality["blocking_errors"]))

    with get_connection(db_path) as conn:
        _create_schema(conn)
        _write_active_rows(conn, records)
        version_id = _store_version_snapshot(
            conn,
            filename=filename,
            records=records,
            quality_score=quality["quality_score"],
        )
        conn.commit()

    append_system_log(
        "dataset",
        "import_csv",
        f"Imported {filename} ({len(records)} rows, quality {quality['quality_score']}/100) as version #{version_id}",
        db_path=db_path,
    )
    return {
        "status": "imported",
        "version_id": version_id,
        "filename": filename,
        "rows": len(records),
        "quality": quality,
    }


def init_db(
    force_reset: bool = False,
    db_path: Path | str = DB_PATH,
    csv_path: Path | str = CSV_PATH,
    default_count: int = 9000,
) -> dict[str, Any]:
    """Initialize SQLite schema and seed 9,000-row 21-column dataset or Kaggle CSV."""
    from data_quality import evaluate_dataframe_quality

    db_file = Path(db_path)
    csv_file = Path(csv_path)

    with get_connection(db_file) as conn:
        needs_upgrade = _schema_needs_upgrade(conn)
        if force_reset or needs_upgrade:
            conn.executescript(
                """
                DROP TABLE IF EXISTS version_snapshots;
                DROP TABLE IF EXISTS import_versions;
                DROP TABLE IF EXISTS student_documents;
                DROP TABLE IF EXISTS placements;
                DROP TABLE IF EXISTS students;
                """
            )

        _create_schema(conn)
        existing_count = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if existing_count > 0 and not force_reset:
            placed_count = conn.execute(
                "SELECT COUNT(*) FROM placements WHERE placed = 1"
            ).fetchone()[0]
            doc_count = conn.execute("SELECT COUNT(*) FROM student_documents").fetchone()[0]
            return {
                "status": "already_initialized",
                "source": "existing_db",
                "students": existing_count,
                "placed": placed_count,
                "documents": doc_count,
                "db_path": str(db_file),
            }

        if csv_file.exists():
            records = _load_kaggle_csv_as_21col(csv_file)
            source = f"csv:{csv_file.name}"
        else:
            records = _generate_synthetic_records(count=default_count, seed=42)
            source = f"synthetic_21col(count={default_count},seed=42)"

        quality = evaluate_dataframe_quality(pd.DataFrame(records))
        _write_active_rows(conn, records)
        version_id = _store_version_snapshot(
            conn,
            filename=source,
            records=records,
            quality_score=quality["quality_score"],
        )
        conn.commit()

        placed_count = sum(1 for r in records if int(r["placed"]) == 1)
        return {
            "status": "initialized",
            "source": source,
            "version_id": version_id,
            "students": len(records),
            "placed": placed_count,
            "documents": len(records),
            "quality_score": quality["quality_score"],
            "db_path": str(db_file),
        }


if __name__ == "__main__":
    summary = init_db(force_reset=True)
    print(
        f"Database ready ({summary['source']}): "
        f"{summary['students']} students, {summary['placed']} placed, "
        f"quality {summary.get('quality_score')}/100 -> {summary['db_path']}"
    )
