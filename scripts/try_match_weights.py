"""Chooses alpha, L, H and the starting minScore of the phase 7 matching (experiment M7.0).

Read-only: it reads skills from MySQL, reads the stored resume vectors from Qdrant and embeds the sample jobs with
the job prefix. Nothing is written to MySQL or Qdrant. Examples (Windows):

    .venv\\Scripts\\python.exe scripts\\try_match_weights.py
    .venv\\Scripts\\python.exe scripts\\try_match_weights.py --resumes 13 21 --jobs my_jobs.json --model-version 11

Score of a pair (decision Q7 of phase 7):
    skill_score    = sum(w_i * has_i) / sum(w_i) over the skills of the job
                     w_i = weight, times 0.5 when the skill is optional; has_i = 1 when the CV has the skill
    semantic_score = clamp((cos - L) / (H - L), 0, 1)
    score          = alpha * skill_score + (1 - alpha) * semantic_score, rounded to 5 digits

Sample jobs: every skill is required with weight 1, unless the job lists its optional skills in "optionalSkills".
Skill names are normalized with app/normalize.py and looked up in skills.normalized_name, then in
skill_aliases.alias. A name the dictionary does not know is left out, as it would be left out of job_skills.
The job text is built the way EMBED_JOB builds it (query prefix, skills in skill id order).

Rule of decision: the configuration that ranks the most pairs right, in both directions, wins; a tie goes to the
larger alpha. relevantResumes of each job is the truth. The minScore part keeps every relevant pair. Four CVs are a
small sample: it only picks a sensible level, and phase 11 measures again.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.normalize import normalize  # noqa: E402

DEFAULT_RESUMES = (13, 14, 15, 21)
DEFAULT_MODEL_VERSION = 11
DEFAULT_JOBS = Path(__file__).resolve().parent / "job_prefix_samples.json"
ALPHAS = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 1.0)
OPTIONAL_FACTOR = 0.5
STARTING_MIN_SCORE = 0.4
THRESHOLD_STEP = 0.05

Config = Tuple[str, float, float, float]
"""(range label, alpha, L, H)."""
Key = Tuple[str, int]
"""(job key, resume id)."""


@dataclass(frozen=True)
class JobSkill:
    skill_id: int
    required: bool
    weight: float


@dataclass
class SampleJob:
    key: str
    skills: List[JobSkill]
    text: str
    relevant: Set[int]


@dataclass(frozen=True)
class Pair:
    job: str
    resume_id: int
    cos: float
    skill: float
    relevant: bool


@dataclass(frozen=True)
class ConfigResult:
    config: Config
    job_correct: int
    job_pairs: int
    resume_correct: int
    resume_pairs: int
    margin: Optional[float]

    @property
    def correct(self) -> int:
        return self.job_correct + self.resume_correct

    @property
    def pairs(self) -> int:
        return self.job_pairs + self.resume_pairs


# Scoring and ranking. Pure functions, no database or Qdrant access.


def skill_weight(skill: JobSkill) -> float:
    return skill.weight * (1.0 if skill.required else OPTIONAL_FACTOR)


def skill_score(job_skills: Sequence[JobSkill], resume_skill_ids: Set[int]) -> float:
    total = sum(skill_weight(skill) for skill in job_skills)
    if total <= 0:
        return 0.0
    owned = sum(skill_weight(skill) for skill in job_skills if skill.skill_id in resume_skill_ids)
    return owned / total


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def semantic_score(cos: float, low: float, high: float) -> float:
    return min(1.0, max(0.0, (cos - low) / (high - low)))


def total_score(alpha: float, skill: float, semantic: float) -> float:
    return round(alpha * skill + (1 - alpha) * semantic, 5)


def percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def make_ranges(cosines: Sequence[float]) -> List[Tuple[str, float, float]]:
    """The two starting (L, H) ranges, and the 5th and 95th percentiles of the measured cosines."""
    ranges = [("default", 0.75, 0.92), ("wider", 0.70, 0.95)]
    low, high = percentile(cosines, 5), percentile(cosines, 95)
    if high > low:
        ranges.append(("measured", low, high))
    return ranges


def make_configs(cosines: Sequence[float]) -> List[Config]:
    return [
        (label, alpha, low, high)
        for label, low, high in make_ranges(cosines)
        for alpha in ALPHAS
    ]


def pair_scores(config: Config, pairs: Sequence[Pair]) -> Dict[Key, float]:
    _, alpha, low, high = config
    return {
        (pair.job, pair.resume_id): total_score(alpha, pair.skill, semantic_score(pair.cos, low, high))
        for pair in pairs
    }


def evaluate(
    config: Config,
    scores: Dict[Key, float],
    relevant: Mapping[str, Set[int]],
    job_keys: Sequence[str],
    resume_ids: Sequence[int],
) -> ConfigResult:
    job_correct = job_pairs = 0
    for job in job_keys:
        good = relevant[job]
        for resume_id in good:
            for other in resume_ids:
                if other in good:
                    continue
                job_pairs += 1
                job_correct += int(scores[(job, resume_id)] > scores[(job, other)])

    resume_correct = resume_pairs = 0
    for resume_id in resume_ids:
        good_jobs = [job for job in job_keys if resume_id in relevant[job]]
        other_jobs = [job for job in job_keys if resume_id not in relevant[job]]
        for good in good_jobs:
            for other in other_jobs:
                resume_pairs += 1
                resume_correct += int(scores[(good, resume_id)] > scores[(other, resume_id)])

    hits = [scores[(job, r)] for job in job_keys for r in resume_ids if r in relevant[job]]
    misses = [scores[(job, r)] for job in job_keys for r in resume_ids if r not in relevant[job]]
    margin = (sum(hits) / len(hits) - sum(misses) / len(misses)) if hits and misses else None
    return ConfigResult(config, job_correct, job_pairs, resume_correct, resume_pairs, margin)


def choose(results: Sequence[ConfigResult]) -> ConfigResult:
    """Most pairs ranked right; a tie goes to the larger alpha, then to the earlier configuration."""
    return max(results, key=lambda result: (result.correct, result.config[1]))


# Database and Qdrant access. Read-only.


def load_skill_dictionary(cur) -> Tuple[Dict[str, int], Dict[int, str]]:
    cur.execute("SELECT id, name, normalized_name FROM skills")
    rows = cur.fetchall()
    by_name = {row["normalized_name"]: row["id"] for row in rows}
    names = {row["id"]: row["name"] for row in rows}
    cur.execute("SELECT skill_id, alias FROM skill_aliases")
    for row in cur.fetchall():
        by_name.setdefault(row["alias"], row["skill_id"])
    return by_name, names


def load_resumes(cur, resume_ids: Sequence[int], model_version: int) -> Dict[int, Tuple[str, Set[int]]]:
    """Resume id -> (vector_ref, skill ids), for the resumes that are DONE, not deleted and embedded."""
    loaded: Dict[int, Tuple[str, Set[int]]] = {}
    for resume_id in resume_ids:
        cur.execute("SELECT parse_status, deleted_at FROM resumes WHERE id = %s", (resume_id,))
        row = cur.fetchone()
        if row is None or row["deleted_at"] is not None or row["parse_status"] != "DONE":
            print(f"CV {resume_id} skipped: missing, deleted or not DONE", file=sys.stderr)
            continue
        cur.execute(
            "SELECT vector_ref FROM resume_embeddings WHERE resume_id = %s AND model_version_id = %s",
            (resume_id, model_version),
        )
        embedding = cur.fetchone()
        if embedding is None:
            print(f"CV {resume_id} skipped: no embedding for model version {model_version}", file=sys.stderr)
            continue
        cur.execute("SELECT skill_id FROM resume_skills WHERE resume_id = %s", (resume_id,))
        skill_ids = {row["skill_id"] for row in cur.fetchall()}
        loaded[resume_id] = (embedding["vector_ref"], skill_ids)
    return loaded


def load_resume_vectors(client, collection: str, refs: Mapping[int, str]) -> Dict[int, List[float]]:
    """The stored resume vectors, fetched in one batch by point id."""
    by_point = {ref: resume_id for resume_id, ref in refs.items()}
    records = client.retrieve(collection_name=collection, ids=list(by_point), with_vectors=True)
    vectors: Dict[int, List[float]] = {}
    for record in records:
        resume_id = by_point.get(str(record.id))
        if resume_id is None or record.vector is None:
            continue
        vectors[resume_id] = [float(value) for value in record.vector]
    for resume_id in refs:
        if resume_id not in vectors:
            print(f"CV {resume_id} skipped: no vector in {collection}", file=sys.stderr)
    return vectors


def build_sample_jobs(
    raw_jobs: Sequence[dict],
    by_name: Mapping[str, int],
    names: Mapping[int, str],
    build_job_input: Callable[..., str],
    loaded_resume_ids: Set[int],
) -> List[SampleJob]:
    jobs = []
    for raw in raw_jobs:
        optional = {normalize(name) for name in raw.get("optionalSkills") or []}
        found: Dict[int, JobSkill] = {}
        for name in raw.get("skills") or []:
            normalized = normalize(name)
            skill_id = by_name.get(normalized)
            if skill_id is None:
                print(f"Job {raw['key']}: skill '{name}' is not in the dictionary, left out", file=sys.stderr)
                continue
            found.setdefault(skill_id, JobSkill(skill_id, normalized not in optional, 1.0))
        skills = [found[skill_id] for skill_id in sorted(found)]
        text = build_job_input(
            raw.get("title"),
            [names[skill.skill_id] for skill in skills],
            raw.get("requirements"),
            raw.get("description"),
        )
        relevant = set(raw.get("relevantResumes") or []) & loaded_resume_ids
        jobs.append(SampleJob(raw["key"], skills, text, relevant))
    return jobs


# Output.


def print_grid(results: Sequence[ConfigResult]) -> None:
    print(f"{'range':<9}{'alpha':>6}{'L':>9}{'H':>9}  {'job->CVs':>9}  {'CV->jobs':>9}  {'total':>8}  {'margin':>9}")
    for result in results:
        label, alpha, low, high = result.config
        margin = "n/a" if result.margin is None else f"{result.margin:+.4f}"
        print(
            f"{label:<9}{alpha:>6.2f}{low:>9.4f}{high:>9.4f}  "
            f"{str(result.job_correct) + '/' + str(result.job_pairs):>9}  "
            f"{str(result.resume_correct) + '/' + str(result.resume_pairs):>9}  "
            f"{str(result.correct) + '/' + str(result.pairs):>8}  {margin:>9}"
        )


def print_pairs(config: Config, pairs: Sequence[Pair]) -> None:
    _, _, low, high = config
    scores = pair_scores(config, pairs)
    print("Pairs of the chosen configuration, best first (* = relevant):")
    print(f"  {'job':<18}{'CV':>5}{'cos':>9}{'skill':>8}{'semantic':>10}{'score':>8}")
    for pair in sorted(pairs, key=lambda p: scores[(p.job, p.resume_id)], reverse=True):
        mark = "*" if pair.relevant else " "
        semantic = semantic_score(pair.cos, low, high)
        print(
            f"{mark} {pair.job:<18}{pair.resume_id:>5}{pair.cos:>9.4f}{pair.skill:>8.4f}"
            f"{semantic:>10.4f}{scores[(pair.job, pair.resume_id)]:>8.4f}"
        )


def print_min_score(config: Config, pairs: Sequence[Pair]) -> None:
    scores = pair_scores(config, pairs)
    hits = [scores[(p.job, p.resume_id)] for p in pairs if p.relevant]
    misses = [scores[(p.job, p.resume_id)] for p in pairs if not p.relevant]
    if not hits:
        return
    lowest_hit = min(hits)
    suggested = round(math.floor(lowest_hit / THRESHOLD_STEP + 1e-9) * THRESHOLD_STEP, 2)
    print("\nminScore:")
    print(f"  lowest relevant pair scores {lowest_hit:.4f}; highest 0.05 step not above it: {suggested:.2f}")
    print(
        f"  at {suggested:.2f}: keeps {sum(h >= suggested for h in hits)}/{len(hits)} relevant pairs, "
        f"drops {sum(m < suggested for m in misses)}/{len(misses)} other pairs"
    )
    print(
        f"  at {STARTING_MIN_SCORE:.2f} (starting value): keeps {sum(h >= STARTING_MIN_SCORE for h in hits)}/{len(hits)}"
        f" relevant pairs, drops {sum(m < STARTING_MIN_SCORE for m in misses)}/{len(misses)} other pairs"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resumes", nargs="+", type=int, default=list(DEFAULT_RESUMES), help="resume ids")
    parser.add_argument("--jobs", type=Path, default=DEFAULT_JOBS, help="JSON file of sample jobs")
    parser.add_argument(
        "--model-version", type=int, default=DEFAULT_MODEL_VERSION,
        help="model_versions.id of the resume vectors (11 on the dev machine)",
    )
    args = parser.parse_args()

    from qdrant_client import QdrantClient

    from app.config import get_settings
    from app.db import connect
    from app.embed.model import Embedder
    from app.embed.vector_store import RESUMES, collection_name
    from app.tasks.embed_job import build_job_input

    settings = get_settings()
    raw_jobs = json.loads(args.jobs.read_text(encoding="utf-8"))["jobs"]

    conn = connect(settings)
    try:
        with conn.cursor() as cur:
            by_name, names = load_skill_dictionary(cur)
            resumes = load_resumes(cur, args.resumes, args.model_version)
    finally:
        conn.close()
    if not resumes:
        print("No usable CV", file=sys.stderr)
        return 1

    client = QdrantClient(url=settings.qdrant_url, timeout=30)
    vectors = load_resume_vectors(
        client,
        collection_name(args.model_version, RESUMES),
        {resume_id: ref for resume_id, (ref, _) in resumes.items()},
    )
    resume_ids = [resume_id for resume_id in args.resumes if resume_id in vectors]
    if not resume_ids:
        print("No CV with a stored vector", file=sys.stderr)
        return 1

    jobs = build_sample_jobs(raw_jobs, by_name, names, build_job_input, set(resume_ids))
    if not any(job.relevant for job in jobs):
        print("No relevant pair: fill relevantResumes in the jobs file", file=sys.stderr)
        return 1

    print(f"Loading {settings.embedding_model}")
    embedder = Embedder(settings.embedding_model)
    job_vectors = {job.key: embedder.embed(job.text) for job in jobs}
    resume_skill_ids = {resume_id: skill_ids for resume_id, (_, skill_ids) in resumes.items()}
    pairs = [
        Pair(
            job=job.key,
            resume_id=resume_id,
            cos=cosine(job_vectors[job.key], vectors[resume_id]),
            skill=skill_score(job.skills, resume_skill_ids[resume_id]),
            relevant=resume_id in job.relevant,
        )
        for job in jobs
        for resume_id in resume_ids
    ]

    cosines = [pair.cos for pair in pairs]
    print(f"CVs: {', '.join(str(r) for r in resume_ids)} (model version {args.model_version})")
    print(f"Jobs: {len(jobs)}; relevant pairs: {sum(len(job.relevant) for job in jobs)} of {len(pairs)}")
    print(
        f"Measured cosine: min {min(cosines):.4f}, 5th {percentile(cosines, 5):.4f}, "
        f"95th {percentile(cosines, 95):.4f}, max {max(cosines):.4f}\n"
    )

    relevant = {job.key: job.relevant for job in jobs}
    job_keys = [job.key for job in jobs]
    results = [
        evaluate(config, pair_scores(config, pairs), relevant, job_keys, resume_ids)
        for config in make_configs(cosines)
    ]
    print_grid(results)

    best = choose(results)
    label, alpha, low, high = best.config
    print(
        f"\nRule picks: range {label}, alpha {alpha}, L {low:.4f}, H {high:.4f} "
        f"({best.correct}/{best.pairs} pairs ranked right)\n"
    )
    print_pairs(best.config, pairs)
    print_min_score(best.config, pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
