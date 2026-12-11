"""The daily evaluation job (UC-50).

It reads the latest recommendation list of every candidate for each matching model version, and the clicks and
dismissals on those lists, then writes one row per (model version, K) into ``evaluation_results``. The job runs when
the queue is idle and the last run is more than ``INTERVAL_HOURS`` old, so a PC that was off at the planned time runs
it on the next start instead of skipping the day (plan P11-8). It never raises into the worker loop.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pymysql
from pymysql.connections import Connection

from app.db import transaction
from app.evaluation import metrics
from app.evaluation.metrics import K_VALUES, Sample

log = logging.getLogger(__name__)

INTERVAL_HOURS = 24
CHECK_EVERY_SECONDS = 600.0

CLICK = "RECOMMEND_CLICK"
DISMISS = "RECOMMEND_DISMISS"

# One row per candidate: the latest list of the version. Lists are kept as history, so only the newest one counts.
_LATEST_LISTS = (
    "SELECT rb.id AS batch_id, rb.candidate_id FROM recommendation_batches rb "
    "WHERE rb.model_version_id = %s AND rb.generated_at = ("
    "SELECT MAX(b.generated_at) FROM recommendation_batches b "
    "WHERE b.candidate_id = rb.candidate_id AND b.model_version_id = rb.model_version_id) "
    "ORDER BY rb.candidate_id, rb.id"
)
_ITEMS_OF_LATEST_LISTS = (
    "SELECT ri.batch_id, ri.job_id, ri.rank_no FROM recommendation_items ri "
    "JOIN recommendation_batches rb ON rb.id = ri.batch_id "
    "WHERE rb.model_version_id = %s AND rb.generated_at = ("
    "SELECT MAX(b.generated_at) FROM recommendation_batches b "
    "WHERE b.candidate_id = rb.candidate_id AND b.model_version_id = rb.model_version_id) "
    "ORDER BY ri.batch_id, ri.rank_no"
)
_FEEDBACK_EVENTS = (
    "SELECT e.candidate_id, e.job_id, e.event_type, "
    "JSON_UNQUOTE(JSON_EXTRACT(e.metadata, '$.batchId')) AS batch_id "
    "FROM candidate_job_events e WHERE e.event_type IN ('RECOMMEND_CLICK', 'RECOMMEND_DISMISS')"
)
_MATCHING_VERSIONS = "SELECT id FROM model_versions WHERE task = 'MATCHING' ORDER BY id"
_IS_DUE = (
    "SELECT (MAX(computed_at) IS NULL OR MAX(computed_at) < NOW(6) - INTERVAL %s HOUR) AS due "
    "FROM evaluation_results"
)
_UPSERT = (
    "INSERT INTO evaluation_results (model_version_id, k, precision_at_k, recall_at_k, ndcg_at_k, sample_size, "
    "excluded_candidates, computed_at) VALUES (%s, %s, %s, %s, %s, %s, %s, NOW(6)) "
    "ON DUPLICATE KEY UPDATE precision_at_k = VALUES(precision_at_k), recall_at_k = VALUES(recall_at_k), "
    "ndcg_at_k = VALUES(ndcg_at_k), sample_size = VALUES(sample_size), "
    "excluded_candidates = VALUES(excluded_candidates), computed_at = VALUES(computed_at)"
)


@dataclass(frozen=True)
class LatestList:
    """The newest recommendation list of one candidate for one matching model version."""

    candidate_id: int
    batch_id: str


@dataclass(frozen=True)
class FeedbackEvent:
    """A click or dismissal on a recommended job, with the list it was made in (metadata batchId)."""

    candidate_id: int
    job_id: int
    event_type: str
    batch_id: Optional[str]


def build_samples(
    latest: Sequence[LatestList],
    ranked_job_ids: Dict[str, List[int]],
    events: Sequence[FeedbackEvent],
) -> Tuple[List[Sample], int]:
    """The samples of one version, and how many candidates were left out for never clicking a job.

    A job is relevant in a list when the candidate clicked it in that list and did not dismiss it there. Every click
    of the candidate, in any list, is the ground truth for recall (P11-4).
    """
    clicked_ever: Dict[int, Set[int]] = {}
    clicked_in_list: Dict[str, Set[int]] = {}
    dismissed_in_list: Dict[str, Set[int]] = {}
    for event in events:
        if event.event_type == CLICK:
            clicked_ever.setdefault(event.candidate_id, set()).add(event.job_id)
            if event.batch_id is not None:
                clicked_in_list.setdefault(event.batch_id, set()).add(event.job_id)
        elif event.event_type == DISMISS and event.batch_id is not None:
            dismissed_in_list.setdefault(event.batch_id, set()).add(event.job_id)

    samples: List[Sample] = []
    excluded = 0
    seen: Set[int] = set()
    for record in latest:
        if record.candidate_id in seen:
            continue
        seen.add(record.candidate_id)
        history = clicked_ever.get(record.candidate_id)
        if not history:
            excluded += 1
            continue
        clicked = clicked_in_list.get(record.batch_id, set())
        dismissed = dismissed_in_list.get(record.batch_id, set())
        samples.append(
            Sample(
                ranked_job_ids=tuple(ranked_job_ids.get(record.batch_id, [])),
                relevant_job_ids=frozenset(job for job in clicked if job not in dismissed),
                all_clicked_job_ids=frozenset(history),
            )
        )
    return samples, excluded


def is_due(conn: Connection) -> bool:
    """True when nothing was computed yet, or the last computation is older than ``INTERVAL_HOURS``."""
    with transaction(conn) as cur:
        cur.execute(_IS_DUE, (INTERVAL_HOURS,))
        return bool(cur.fetchone()["due"])


def run(conn: Connection) -> int:
    """Computes and stores the numbers of every matching model version. Returns how many versions were written."""
    with transaction(conn) as cur:
        cur.execute(_MATCHING_VERSIONS)
        version_ids = [row["id"] for row in cur.fetchall()]
        cur.execute(_FEEDBACK_EVENTS)
        events = [
            FeedbackEvent(row["candidate_id"], row["job_id"], row["event_type"], row["batch_id"])
            for row in cur.fetchall()
        ]
        for version_id in version_ids:
            cur.execute(_LATEST_LISTS, (version_id,))
            latest = [LatestList(row["candidate_id"], row["batch_id"]) for row in cur.fetchall()]
            cur.execute(_ITEMS_OF_LATEST_LISTS, (version_id,))
            ranked: Dict[str, List[int]] = {}
            for row in cur.fetchall():
                ranked.setdefault(row["batch_id"], []).append(row["job_id"])
            samples, excluded = build_samples(latest, ranked, events)
            for k in K_VALUES:
                agg = metrics.aggregate(metrics.score_sample(sample, k) for sample in samples)
                cur.execute(
                    _UPSERT,
                    (version_id, k, round(agg.precision, 5), round(agg.recall, 5), round(agg.ndcg, 5),
                     agg.sample_size, excluded),
                )
            log.info("Evaluation of matching version %s: %s candidates, %s left out", version_id,
                     len(samples), excluded)
    return len(version_ids)


class EvaluationJob:
    """Checks at most every ``check_every_seconds`` whether the job is due, and runs it when the queue is idle."""

    def __init__(self, check_every_seconds: float = CHECK_EVERY_SECONDS) -> None:
        self._check_every = check_every_seconds
        self._next_check = 0.0

    def on_idle(self, conn: Connection) -> None:
        if time.monotonic() < self._next_check:
            return
        self._next_check = time.monotonic() + self._check_every
        try:
            if not is_due(conn):
                return
            versions = run(conn)
            log.info("Evaluation finished for %s matching versions", versions)
        except pymysql.MySQLError as ex:
            log.warning("Evaluation failed (%s), trying again later", ex.__class__.__name__)
        except Exception:  # noqa: BLE001 - a bug here must not stop the worker; the log has the traceback
            log.exception("Evaluation failed, trying again later")
