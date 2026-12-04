"""Checks that the services the worker needs are reachable: MySQL (required), Ollama and Qdrant.

Run from the repository root: python scripts/check_connections.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import connect  # noqa: E402

REQUIRED_TABLES = (
    "resumes",
    "skills",
    "skill_aliases",
    "ai_processing_jobs",
    "model_versions",
    "resume_extractions",
    "resume_skills",
    "resume_embeddings",
)


def check_mysql() -> bool:
    settings = get_settings()
    try:
        conn = connect(settings)
    except Exception as ex:  # noqa: BLE001 - report any connection problem
        print(f"[FAIL] MySQL {settings.db_host}:{settings.db_port}/{settings.db_name}: {ex}")
        return False
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = DATABASE()"
            )
            existing = {row["name"] for row in cur.fetchall()}
            missing = [t for t in REQUIRED_TABLES if t not in existing]
            if missing:
                print(f"[FAIL] MySQL: missing tables {missing}. Run recruitment-be once so Flyway migrates.")
                return False
            cur.execute("SELECT COUNT(*) AS n FROM skills")
            skills = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM skill_aliases")
            aliases = cur.fetchone()["n"]
            cur.execute("SELECT status, COUNT(*) AS n FROM ai_processing_jobs GROUP BY status")
            jobs = {row["status"]: row["n"] for row in cur.fetchall()}
            cur.execute("SELECT NOW(6) AS now")
            now = cur.fetchone()["now"]
        print(f"[ OK ] MySQL: {skills} skills, {aliases} aliases, jobs by status {jobs or '{}'}, NOW() = {now}")
        return True
    finally:
        conn.close()


def check_http(name: str, url: str) -> bool:
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
    except requests.RequestException as ex:
        print(f"[WARN] {name} at {url} is not reachable: {ex.__class__.__name__}")
        return False
    print(f"[ OK ] {name}: {response.text.strip()[:120]}")
    return True


def main() -> int:
    settings = get_settings()
    mysql_ok = check_mysql()
    check_http("Ollama", settings.ollama_url.rstrip("/") + "/api/version")
    check_http("Qdrant", settings.qdrant_url.rstrip("/") + "/")
    return 0 if mysql_ok else 1


if __name__ == "__main__":
    sys.exit(main())
