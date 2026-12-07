"""Adds AI jobs by hand, to test the worker before recruitment-be creates them.

    python scripts\\enqueue.py 12                  # PARSE_RESUME for resume 12
    python scripts\\enqueue.py 12 15 --task EMBED_RESUME
    python scripts\\enqueue.py --latest            # PARSE_RESUME for the newest resume that is not deleted
    python scripts\\enqueue.py --status 12         # jobs, parse_status, extraction and embedding of resume 12

Only ids and statuses are printed, never resume content.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import connect, transaction  # noqa: E402
from app.queue import PARSE_RESUME, TASK_TYPES, enqueue  # noqa: E402


def show_status(cur, resume_id: int) -> None:
    cur.execute("SELECT parse_status, deleted_at FROM resumes WHERE id = %s", (resume_id,))
    resume = cur.fetchone()
    if resume is None:
        print(f"Resume {resume_id} does not exist")
        return
    deleted = " (deleted)" if resume["deleted_at"] is not None else ""
    print(f"Resume {resume_id}: parse_status {resume['parse_status']}{deleted}")
    cur.execute(
        "SELECT id, task_type, status, attempts, max_attempts, error_message, created_at, completed_at "
        "FROM ai_processing_jobs WHERE resume_id = %s ORDER BY created_at DESC LIMIT 10",
        (resume_id,),
    )
    for job in cur.fetchall():
        print(
            f"  {job['created_at']:%Y-%m-%d %H:%M:%S} {job['task_type']:<12} {job['status']:<9} "
            f"attempts {job['attempts']}/{job['max_attempts']}  {job['id']}"
            + (f"  {job['error_message']}" if job["error_message"] else "")
        )
    cur.execute(
        "SELECT e.model_version_id, m.model_name, m.version, e.confidence, e.created_at, "
        "(SELECT COUNT(*) FROM resume_skills s WHERE s.resume_id = e.resume_id) AS skills "
        "FROM resume_extractions e JOIN model_versions m ON m.id = e.model_version_id "
        "WHERE e.resume_id = %s ORDER BY e.created_at DESC",
        (resume_id,),
    )
    for row in cur.fetchall():
        print(
            f"  extraction by {row['model_name']} {row['version']} (model_versions.id {row['model_version_id']}): "
            f"confidence {row['confidence']}, {row['skills']} skills, {row['created_at']:%Y-%m-%d %H:%M:%S}"
        )
    cur.execute(
        "SELECT e.model_version_id, m.model_name, e.vector_ref, e.created_at FROM resume_embeddings e "
        "JOIN model_versions m ON m.id = e.model_version_id WHERE e.resume_id = %s ORDER BY e.created_at DESC",
        (resume_id,),
    )
    for row in cur.fetchall():
        print(
            f"  embedding by {row['model_name']} in Qdrant collection resumes_mv{row['model_version_id']}, "
            f"point {row['vector_ref']}, {row['created_at']:%Y-%m-%d %H:%M:%S}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("resume_ids", nargs="*", type=int, help="ids of rows in resumes")
    parser.add_argument("--task", default=PARSE_RESUME, choices=TASK_TYPES)
    parser.add_argument("--latest", action="store_true", help="use the newest resume that is not deleted")
    parser.add_argument("--status", action="store_true", help="only show jobs and parse_status")
    args = parser.parse_args()

    conn = connect()
    try:
        with transaction(conn) as cur:
            resume_ids = list(args.resume_ids)
            if args.latest:
                cur.execute("SELECT id FROM resumes WHERE deleted_at IS NULL ORDER BY created_at DESC LIMIT 1")
                row = cur.fetchone()
                if row is None:
                    print("There is no resume; upload one through recruitment-be first", file=sys.stderr)
                    return 1
                resume_ids.append(row["id"])
            if not resume_ids:
                parser.error("give resume ids or --latest")

            if args.status:
                for resume_id in resume_ids:
                    show_status(cur, resume_id)
                return 0

            for resume_id in resume_ids:
                cur.execute("SELECT deleted_at FROM resumes WHERE id = %s", (resume_id,))
                resume = cur.fetchone()
                if resume is None:
                    print(f"Resume {resume_id} does not exist, skipped", file=sys.stderr)
                    continue
                job_id = enqueue(cur, args.task, resume_id)
                note = " (the resume is deleted: the worker will skip it)" if resume["deleted_at"] else ""
                print(f"Queued {args.task} {job_id} for resume {resume_id}{note}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
