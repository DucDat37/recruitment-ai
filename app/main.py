"""The worker: claims AI jobs from MySQL and runs them one at a time.

Run from the repository root with ``python -m app.main``. Ctrl+C finishes the current job and stops; a second
Ctrl+C stops at once (the job is then requeued as stale after ``STALE_JOB_MINUTES``).

It handles ``PARSE_RESUME`` (UC-20), ``EMBED_RESUME`` (UC-21), ``EMBED_JOB`` (UC-26, job postings) and
``MATCH_RESUME`` and ``MATCH_JOB`` (UC-29, scores of resume and job pairs). When the queue is idle it also runs
the daily evaluation of the matching model (UC-50, ``app/evaluation``). Start-up loads the embedding model, which
the first time downloads it (about 1 GB), and registers the model rows in ``model_versions``; resumes and job
postings share the embedding model row.
The log never contains resume or job content: only queue ids, task types, resume or job ids, outcomes and timings.
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from typing import Callable, Dict, Optional

import pymysql
import requests
from pymysql.connections import Connection

from app.evaluation.job import EvaluationJob
from app.rollout import Rollout
from app import model_registry, queue
from app.config import Settings, get_settings
from app.embed.model import MODEL_VERSION as EMBEDDING_VERSION
from app.embed.model import Embedder
from app.embed.vector_store import VectorStore
from app.db import connect
from app.errors import PermanentError, TransientError
from app.extract.llm import PROMPT_VERSION, LlmExtractor
from app.match.score import MODEL_NAME as MATCH_MODEL_NAME
from app.match.score import MODEL_VERSION as MATCH_MODEL_VERSION
from app.match.score import MatchWeights
from app.storage import ResumeStorage, StorageNotConfiguredError
from app.tasks.embed_job import EmbedJobTask
from app.tasks.embed_resume import EmbedResumeTask
from app.tasks.match_job import MatchJobTask
from app.tasks.match_resume import MatchResumeTask
from app.tasks.parse_resume import ParseResumeTask

log = logging.getLogger("worker")

Handler = Callable[[Connection, queue.Job], str]

DB_RETRY_SECONDS = 10


class Worker:
    def __init__(
        self,
        settings: Settings,
        handlers: Dict[str, Handler],
        on_idle: Optional[Callable[[Connection], None]] = None,
    ) -> None:
        self._settings = settings
        self._handlers = handlers
        self._on_idle = on_idle
        self._task_types = tuple(handlers)
        self._conn: Optional[Connection] = None
        self._stopping = False

    def request_stop(self) -> None:
        self._stopping = True

    @property
    def stopping(self) -> bool:
        return self._stopping

    def run(self, conn: Connection) -> None:
        self._conn = conn
        log.info("Started for %s jobs (Ctrl+C to stop)", ", ".join(self._task_types))
        idle_logged = False
        try:
            while not self._stopping:
                try:
                    self._ensure_connection()
                    for job_id in queue.requeue_stale(self._conn, self._settings.stale_job_minutes, self._task_types):
                        log.warning("Job %s was RUNNING for too long and was requeued or failed", job_id)
                    job = queue.claim(self._conn, self._task_types)
                except pymysql.MySQLError as ex:
                    log.warning("MySQL error (%s), trying again in %s s", ex.__class__.__name__, DB_RETRY_SECONDS)
                    self._sleep(DB_RETRY_SECONDS)
                    continue
                if job is None:
                    if not idle_logged:
                        log.info("No job in the queue; waiting (Ctrl+C to stop)")
                        idle_logged = True
                    self._run_idle_check()
                    self._sleep(self._settings.poll_interval_seconds)
                    continue
                idle_logged = False
                self.process(job)
        finally:
            if self._conn is not conn:
                _close_quietly(self._conn)
        log.info("Stopped")

    def _run_idle_check(self) -> None:
        """Lets the model rollout check its progress. A MySQL error only delays the check."""
        if self._on_idle is None:
            return
        try:
            self._on_idle(self._conn)
        except pymysql.MySQLError as ex:
            log.warning("Model rollout check failed (%s), trying again later", ex.__class__.__name__)

    def _ensure_connection(self) -> None:
        """Replaces the connection when MySQL dropped it (restart, idle timeout)."""
        try:
            self._conn.ping(reconnect=False)
        except pymysql.MySQLError:
            _close_quietly(self._conn)
            self._conn = connect(self._settings)
            log.info("Reconnected to MySQL")

    def process(self, job: queue.Job) -> None:
        started = time.perf_counter()
        target = f"job {job.job_id}" if job.task_type in queue.JOB_TASKS else f"resume {job.resume_id}"
        label = f"Job {job.id} {job.task_type} {target} (attempt {job.attempts}/{job.max_attempts})"
        try:
            summary = self._handlers[job.task_type](self._conn, job)
        except queue.JobLostError:
            log.warning("%s: no longer RUNNING for this worker, result dropped", label)
            return
        except PermanentError as ex:
            self._fail(job, label, str(ex), permanent=True, started=started)
            return
        except TransientError as ex:
            self._fail(job, label, str(ex), permanent=False, started=started)
            return
        except Exception as ex:  # noqa: BLE001 - any other error is retried like a transient one
            log.exception("%s: unexpected error", label)
            self._fail(job, label, f"UNEXPECTED: {ex.__class__.__name__}", permanent=False, started=started)
            return
        log.info("%s: %s in %.1f s", label, summary, time.perf_counter() - started)

    def _fail(self, job: queue.Job, label: str, message: str, permanent: bool, started: float) -> None:
        try:
            status = queue.fail(self._conn, job, message, permanent)
        except pymysql.MySQLError as ex:
            log.error("%s: %s, and recording the failure failed (%s)", label, message, ex.__class__.__name__)
            return
        log.warning("%s: %s -> %s in %.1f s", label, message, status, time.perf_counter() - started)

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stopping and time.monotonic() < end:
            time.sleep(min(0.2, max(0.0, end - time.monotonic())))


def _close_quietly(conn: Optional[Connection]) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except pymysql.MySQLError:
        pass


def check_ollama(settings: Settings) -> None:
    """Warns when Ollama is down or the model is not pulled; jobs are retried until it is fixed."""
    try:
        response = requests.get(settings.ollama_url.rstrip("/") + "/api/tags", timeout=5)
        response.raise_for_status()
        names = {item.get("name") for item in response.json().get("models", [])}
    except (requests.RequestException, ValueError) as ex:
        log.warning("Ollama at %s is not reachable (%s); start it with: ollama serve",
                    settings.ollama_url, ex.__class__.__name__)
        return
    if settings.llm_model not in names:
        log.warning("Model %s is not pulled; run: ollama pull %s", settings.llm_model, settings.llm_model)


def check_qdrant(settings: Settings) -> None:
    """Warns when Qdrant is down; embedding and matching jobs are retried until it is started."""
    try:
        requests.get(settings.qdrant_url.rstrip("/") + "/", timeout=5).raise_for_status()
    except requests.RequestException as ex:
        log.warning("Qdrant at %s is not reachable (%s); start it with: docker compose up -d",
                    settings.qdrant_url, ex.__class__.__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per Ollama request adds nothing
    settings = get_settings()
    try:
        storage = ResumeStorage(settings)
    except StorageNotConfiguredError:
        log.error("CLOUDINARY_URL is not set in .env; the worker cannot download resumes")
        return 1
    try:
        conn = connect(settings)
    except pymysql.MySQLError as ex:
        log.error("Cannot connect to MySQL %s:%s/%s (%s)", settings.db_host, settings.db_port, settings.db_name, ex)
        return 1

    try:
        extraction = model_registry.ensure_row(
            conn, model_registry.TASK_EXTRACTION, settings.llm_model, PROMPT_VERSION
        )
        model_version_id = extraction.id
        log.info("Extraction model %s %s is model_versions.id %s", settings.llm_model, PROMPT_VERSION,
                 model_version_id)
        check_ollama(settings)

        log.info("Loading embedding model %s (the first start downloads about 1 GB)", settings.embedding_model)
        try:
            embedder = Embedder(settings.embedding_model)
        except Exception as ex:  # noqa: BLE001 - download or load problems of any kind
            log.error("Cannot load embedding model %s (%s: %s)", settings.embedding_model,
                      ex.__class__.__name__, ex)
            return 1
        # A new embedding row starts as DRAFT; app/rollout.py activates it once its vectors are complete.
        embedding = model_registry.ensure_row(
            conn, model_registry.TASK_EMBEDDING, settings.embedding_model, EMBEDDING_VERSION, embedder.dimensions,
            activate_now=False,
        )
        embedding_version_id = embedding.id
        log.info("Embedding model %s (%s dimensions) is model_versions.id %s", settings.embedding_model,
                 embedder.dimensions, embedding_version_id)
        try:
            weights = MatchWeights(
                alpha=settings.match_alpha,
                low=settings.match_low,
                high=settings.match_high,
                optional_skill_factor=settings.match_optional_skill_factor,
            )
        except ValueError as ex:
            log.error("Invalid matching settings: %s", ex)
            return 1
        # The matching row waits for a DRAFT embedding row: it must not serve before its embedding does.
        matching = model_registry.ensure_row(
            conn,
            model_registry.TASK_MATCHING,
            MATCH_MODEL_NAME,
            MATCH_MODEL_VERSION,
            metrics=weights.as_metrics(embedding_version_id),
            activate_now=embedding.status == model_registry.STATUS_ACTIVE,
        )
        matching_version_id = matching.id
        rollout = Rollout(embedding, matching)
        rollout.start(conn)
        evaluation = EvaluationJob()
        log.info("Matching model %s %s is model_versions.id %s", MATCH_MODEL_NAME, MATCH_MODEL_VERSION,
                 matching_version_id)
        check_qdrant(settings)

        parse = ParseResumeTask(storage, LlmExtractor(settings), model_version_id, settings.max_text_chars)
        vectors = VectorStore(settings.qdrant_url)
        embed_resume = EmbedResumeTask(embedder, vectors, embedding_version_id)
        embed_job = EmbedJobTask(embedder, vectors, embedding_version_id)
        match_resume = MatchResumeTask(vectors, weights, embedding_version_id, matching_version_id)
        match_job = MatchJobTask(vectors, weights, embedding_version_id, matching_version_id)
        worker = Worker(
            settings,
            {
                queue.PARSE_RESUME: parse.run,
                queue.EMBED_RESUME: embed_resume.run,
                queue.EMBED_JOB: embed_job.run,
                queue.MATCH_RESUME: match_resume.run,
                queue.MATCH_JOB: match_job.run,
            },
            on_idle=lambda idle_conn: (rollout.on_idle(idle_conn), evaluation.on_idle(idle_conn)),
        )

        def on_interrupt(signum, frame):  # noqa: ARG001 - signal handler signature
            if worker.stopping:
                raise KeyboardInterrupt
            worker.request_stop()
            log.info("Stopping after the current job; press Ctrl+C again to quit now")

        signal.signal(signal.SIGINT, on_interrupt)
        worker.run(conn)
    except model_registry.ModelRegistryError as ex:
        log.error("%s", ex)
        return 1
    except KeyboardInterrupt:
        log.warning("Stopped during a job; it is requeued after %s minutes", settings.stale_job_minutes)
    finally:
        _close_quietly(conn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
