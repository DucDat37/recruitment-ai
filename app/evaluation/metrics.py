"""Ranking metrics for one recommendation list, and their average over candidates.

Relevance is binary: a job is relevant to a candidate when the candidate clicked it in that list (P11-2). A job the
candidate dismissed in the same list is not relevant even when it was also clicked (P11-3). Recall uses every job the
candidate ever clicked, in any list (P11-4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence

K_VALUES = (5, 10, 20)


@dataclass(frozen=True)
class Sample:
    """One candidate's latest list for one matching model version.

    ``ranked_job_ids`` holds the jobs of the list in rank order (rank 1 first). ``relevant_job_ids`` are the jobs
    relevant inside this list. ``all_clicked_job_ids`` holds every job the candidate ever clicked, which is the
    ground truth for recall and ideal NDCG.
    """

    ranked_job_ids: Sequence[int]
    relevant_job_ids: frozenset
    all_clicked_job_ids: frozenset


@dataclass(frozen=True)
class SampleScore:
    precision: float
    recall: float
    ndcg: float


@dataclass(frozen=True)
class Aggregate:
    precision: float
    recall: float
    ndcg: float
    sample_size: int


def score_sample(sample: Sample, k: int) -> SampleScore:
    """Precision, recall and NDCG at ``k`` for one sample. The sample must have at least one clicked job.

    Precision always divides by ``k``, so a list shorter than ``k`` is penalised rather than shrunk.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    total_relevant = len(sample.all_clicked_job_ids)
    if total_relevant == 0:
        raise ValueError("a sample needs at least one clicked job")
    rel = [1 if job_id in sample.relevant_job_ids else 0 for job_id in sample.ranked_job_ids[:k]]
    hits = sum(rel)
    dcg = sum(r / math.log2(position + 2) for position, r in enumerate(rel))
    ideal_hits = min(k, total_relevant)
    idcg = sum(1 / math.log2(position + 2) for position in range(ideal_hits))
    return SampleScore(
        precision=hits / k,
        recall=hits / total_relevant,
        ndcg=dcg / idcg,
    )


def aggregate(scores: Iterable[SampleScore]) -> Aggregate:
    """The mean of each metric. With no samples every value is 0 and ``sample_size`` is 0."""
    items: List[SampleScore] = list(scores)
    if not items:
        return Aggregate(precision=0.0, recall=0.0, ndcg=0.0, sample_size=0)
    count = len(items)
    return Aggregate(
        precision=sum(s.precision for s in items) / count,
        recall=sum(s.recall for s in items) / count,
        ndcg=sum(s.ndcg for s in items) / count,
        sample_size=count,
    )
