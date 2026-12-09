"""Adds AI jobs by hand, to test the worker before recruitment-be creates them.

    python scripts\\enqueue.py 12                  # PARSE_RESUME for resume 12
    python scripts\\enqueue.py 12 15 --task EMBED_RESUME
    python scripts\\enqueue.py 12 --task MATCH_RESUME          # score resume 12 with every shown job
    python scripts\\enqueue.py --latest            # PARSE_RESUME for the newest resume that is not deleted
    python scripts\\enqueue.py --status 12         # jobs, parse_status, extraction, embedding and matches of resume 12
    python scripts\\enqueue.py 40 --task EMBED_JOB             # EMBED_JOB for job posting 40
    python scripts\\enqueue.py 40 --task EMBED_JOB --status    # status, queue entries and embedding of job 40
    python scripts\\enqueue.py 40 --task MATCH_JOB             # score job posting 40 with every resume
    python scripts\\enqueue.py 40 --task MATCH_JOB --status    # queue entries, embedding and matches of job 40

With a job task (``EMBED_JOB`` or ``MATCH_JOB``) the ids are job posting ids (``jobs.id``), otherwise resume ids.
Only ids, counts and statuses are printed, never resume or job content.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import connect, transaction  # noqa: E402
from app.queue import JOB_TASKS, PARSE_RESUME, TASK_TYPES, enqueue  # noqa: E402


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
    show_matches(cur, "resume_id", resume_id)


def show_job_status(cur, job_id: int) -> None:
    cur.execute(
        "SELECT status, expires_at, (status = 'PUBLISHED' AND expires_at > NOW(6)) AS published "
        "FROM jobs WHERE id = %s",
        (job_id,),
    )
    row = cur.fetchone()
    if row is None:
        print(f"Job posting {job_id} does not exist")
        return
    shown = "shown" if row["published"] else "not shown"
    print(f"Job posting {job_id}: status {row['status']}, expires_at {row['expires_at']} ({shown})")
    cur.execute(
        "SELECT id, task_type, status, attempts, max_attempts, error_message, created_at, completed_at "
        "FROM ai_processing_jobs WHERE job_id = %s ORDER BY created_at DESC LIMIT 10",
        (job_id,),
    )
    for entry in cur.fetchall():
        print(
            f"  {entry['created_at']:%Y-%m-%d %H:%M:%S} {entry['task_type']:<12} {entry['status']:<9} "
            f"attempts {entry['attempts']}/{entry['max_attempts']}  {entry['id']}"
            + (f"  {entry['error_message']}" if entry["error_message"] else "")
        )
    cur.execute(
        "SELECT e.model_version_id, m.model_name, e.vector_ref, e.source_hash, e.created_at FROM job_embeddings e "
        "JOIN model_versions m ON m.id = e.model_version_id WHERE e.job_id = %s ORDER BY e.created_at DESC",
        (job_id,),
    )
    for row in cur.fetchall():
        print(
            f"  embedding by {row['model_name']} in Qdrant collection jobs_mv{row['model_version_id']}, "
            f"point {row['vector_ref']}, source_hash {row['source_hash'][:12]}..., "
            f"{row['created_at']:%Y-%m-%d %H:%M:%S}"
        )
    show_matches(cur, "job_id", job_id)


def show_matches(cur, column: str, target_id: int) -> None:
    """How many pairs of a resume (``resume_id``) or of a job posting (``job_id``) are stored, and the best score."""
    cur.execute(
        f"SELECT COUNT(*) AS pairs, MAX(score) AS best, MAX(computed_at) AS computed "
        f"FROM match_results WHERE {column} = %s",
        (target_id,),
    )
    row = cur.fetchone()
    if not row["pairs"]:
        print("  matches: none stored yet")
        return
    print(
        f"  matches: {row['pairs']} pairs, best score {row['best']}, "
        f"last computed {row['computed']:%Y-%m-%d %H:%M:%S}"
    )


def enqueue_jobs(cur, job_ids, task: str) -> None:
    for job_id in job_ids:
        cur.execute("SELECT status FROM jobs WHERE id = %s", (job_id,))
        row = cur.fetchone()
        if row is None:
            print(f"Job posting {job_id} does not exist, skipped", file=sys.stderr)
            continue
        queue_id = enqueue(cur, task, job_id=job_id)
        note = "" if row["status"] == "PUBLISHED" else f" (the job is {row['status']}: the worker will skip it)"
        print(f"Queued {task} {queue_id} for job posting {job_id}{note}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "ids", nargs="*", type=int, help="resume ids, or job posting ids with a job task (EMBED_JOB, MATCH_JOB)"
    )
    parser.add_argument("--task", default=PARSE_RESUME, choices=TASK_TYPES)
    parser.add_argument("--latest", action="store_true", help="use the newest resume that is not deleted")
    parser.add_argument("--status", action="store_true", help="only show the queue entries and results")
    args = parser.parse_args()

    conn = connect()
    try:
        with transaction(conn) as cur:
            if args.task in JOB_TASKS:
                if args.latest or not args.ids:
                    parser.error(f"give job posting ids with --task {args.task} (--latest is for resumes)")
                if args.status:
                    for job_id in args.ids:
                        show_job_status(cur, job_id)
                else:
                    enqueue_jobs(cur, args.ids, args.task)
                return 0

            resume_ids = list(args.ids)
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
                queue_id = enqueue(cur, args.task, resume_id)
                note = " (the resume is deleted: the worker will skip it)" if resume["deleted_at"] else ""
                print(f"Queued {args.task} {queue_id} for resume {resume_id}{note}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
