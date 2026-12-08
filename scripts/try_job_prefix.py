"""Compares e5 prefixes for job text before the job embedding is fixed (phase 6, decision Q1).

Read-only: reads parsed resumes from MySQL, embeds them and the sample jobs of
``scripts/job_prefix_samples.json`` with three prefix variants, and prints the cosine scores and how well each
variant ranks the pairs marked as relevant (``relevantResumes`` of each job). Nothing is written to MySQL or
Qdrant. Examples:

    python scripts\\try_job_prefix.py --describe       # headline and skills of each resume, to label the jobs
    python scripts\\try_job_prefix.py                  # resumes 13 14 15 21, all variants
    python scripts\\try_job_prefix.py --resumes 13 21 --jobs my_jobs.json

Variants (job prefix / resume prefix):
    A  "query: "   / "passage: "   resume vectors stay as they are
    B  "passage: " / "passage: "   resume vectors stay as they are
    C  "query: "   / "query: "     resume vectors would have to be recomputed

E5 scores bunch up between about 0.7 and 1.0, so only the order of the scores and the gap between relevant and
other pairs matter, not their absolute values. Only ``--describe`` prints resume content (headline and skills).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.db import connect  # noqa: E402
from app.tasks.embed_resume import PASSAGE_PREFIX, build_input  # noqa: E402

QUERY_PREFIX = "query: "
DEFAULT_RESUMES = (13, 14, 15, 21)
DEFAULT_JOBS = Path(__file__).resolve().parent / "job_prefix_samples.json"
MAX_TOKENS = 512
SAME_MARGIN = 0.01
"""Margins closer than this count as equal when the rule picks a variant."""


@dataclass(frozen=True)
class Variant:
    name: str
    job_prefix: str
    resume_prefix: str


VARIANTS = (
    Variant("A", QUERY_PREFIX, PASSAGE_PREFIX),
    Variant("B", PASSAGE_PREFIX, PASSAGE_PREFIX),
    Variant("C", QUERY_PREFIX, QUERY_PREFIX),
)


@dataclass(frozen=True)
class Resume:
    id: int
    body: str
    """The EMBED_RESUME input without its prefix."""
    headline: Optional[str]
    skills: List[str]


@dataclass(frozen=True)
class Result:
    variant: Variant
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


def build_job_text(prefix: str, job: dict) -> str:
    """The job input planned for EMBED_JOB (decision Q2): blank parts are left out with their line."""
    parts = [
        _labelled("Title: ", job.get("title")),
        _labelled("Skills: ", ", ".join(job.get("skills") or [])),
        (job.get("requirements") or "").strip(),
        (job.get("description") or "").strip(),
    ]
    return prefix + "\n".join(part for part in parts if part)


def _labelled(label: str, value: Optional[str]) -> str:
    value = (value or "").strip()
    return label + value if value else ""


def resume_text(prefix: str, resume: Resume) -> str:
    return prefix + resume.body


def load_resumes(cur, resume_ids: Sequence[int]) -> List[Resume]:
    resumes = []
    for resume_id in resume_ids:
        cur.execute("SELECT parse_status, deleted_at FROM resumes WHERE id = %s", (resume_id,))
        row = cur.fetchone()
        if row is None or row["deleted_at"] is not None or row["parse_status"] != "DONE":
            print(f"Resume {resume_id} skipped: missing, deleted or not DONE", file=sys.stderr)
            continue
        cur.execute(
            "SELECT extracted_text, extracted_data FROM resume_extractions WHERE resume_id = %s "
            "ORDER BY created_at DESC, id DESC LIMIT 1",
            (resume_id,),
        )
        extraction = cur.fetchone()
        if extraction is None:
            print(f"Resume {resume_id} skipped: no extraction", file=sys.stderr)
            continue
        cur.execute(
            "SELECT s.name FROM resume_skills rs JOIN skills s ON s.id = rs.skill_id "
            "WHERE rs.resume_id = %s ORDER BY rs.skill_id",
            (resume_id,),
        )
        skills = [skill["name"] for skill in cur.fetchall()]
        text = build_input(skills, extraction["extracted_text"])
        data = extraction["extracted_data"]
        if isinstance(data, (str, bytes)):
            data = json.loads(data)
        resumes.append(
            Resume(
                id=resume_id,
                body=text[len(PASSAGE_PREFIX):],
                headline=(data or {}).get("headline"),
                skills=skills,
            )
        )
    return resumes


def describe(resumes: Sequence[Resume], jobs: Sequence[dict]) -> None:
    for resume in resumes:
        print(f"Resume {resume.id}: {resume.headline or '(no headline)'}")
        print(f"  {len(resume.skills)} skills: {', '.join(resume.skills) or '-'}")
    print()
    for job in jobs:
        relevant = ", ".join(str(r) for r in job.get("relevantResumes") or []) or "none"
        print(f"Job {job['key']}: {job['title']}  (relevantResumes: {relevant})")


def token_counts(embedder, texts: Dict[str, str]) -> None:
    tokenizer = getattr(getattr(embedder, "_model", None), "tokenizer", None)
    if tokenizer is None:
        return
    print("Input length in tokens (the model reads the first 512):")
    for label, text in texts.items():
        count = len(tokenizer(text, add_special_tokens=True)["input_ids"])
        print(f"  {label:<20} {count:>5}" + ("  cut" if count > MAX_TOKENS else ""))
    print()


def evaluate(
    variant: Variant, scores: Dict[str, Dict[int, float]], jobs: Sequence[dict], resume_ids: Sequence[int]
) -> Result:
    relevant = {job["key"]: set(job.get("relevantResumes") or []) & set(resume_ids) for job in jobs}

    job_correct = job_pairs = 0
    for job in jobs:
        key = job["key"]
        good = relevant[key]
        others = [r for r in resume_ids if r not in good]
        for r in good:
            for o in others:
                job_pairs += 1
                job_correct += scores[key][r] > scores[key][o]

    resume_correct = resume_pairs = 0
    for r in resume_ids:
        good = [job["key"] for job in jobs if r in relevant[job["key"]]]
        others = [job["key"] for job in jobs if r not in relevant[job["key"]]]
        for g in good:
            for o in others:
                resume_pairs += 1
                resume_correct += scores[g][r] > scores[o][r]

    relevant_scores = [scores[key][r] for key, ids in relevant.items() for r in ids]
    other_scores = [scores[job["key"]][r] for job in jobs for r in resume_ids if r not in relevant[job["key"]]]
    margin = None
    if relevant_scores and other_scores:
        margin = sum(relevant_scores) / len(relevant_scores) - sum(other_scores) / len(other_scores)
    return Result(variant, job_correct, job_pairs, resume_correct, resume_pairs, margin)


def print_matrix(variant: Variant, scores, jobs, resume_ids) -> None:
    print(f'Variant {variant.name}: job "{variant.job_prefix}", resume "{variant.resume_prefix}"'
          "  (* marks a relevant pair)")
    print(" " * 18 + "".join(f"{'CV ' + str(r):>9}" for r in resume_ids))
    for job in jobs:
        relevant = set(job.get("relevantResumes") or [])
        cells = "".join(
            f"{('*' if r in relevant else ' ') + format(scores[job['key']][r], '.4f'):>9}" for r in resume_ids
        )
        print(f"{job['key']:<18}{cells}")


def suggest(results: Sequence[Result]) -> Result:
    """The rule of decision Q1: most pairs ranked right, then the larger margin; B over A when they are equal;
    C only when clearly better, because it means recomputing every resume vector."""
    by_name = {result.variant.name: result for result in results}
    a, b, c = by_name["A"], by_name["B"], by_name["C"]
    best = b if (b.correct, _m(b) + SAME_MARGIN) >= (a.correct, _m(a)) else a
    # C is measured against the stronger of A and B, not against B picked for being as good as A.
    strongest = max((a, b), key=lambda result: (result.correct, _m(result)))
    if c.correct > strongest.correct or (c.correct == strongest.correct and _m(c) > _m(strongest) + SAME_MARGIN):
        return c
    return best


def _m(result: Result) -> float:
    return result.margin if result.margin is not None else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resumes", nargs="+", type=int, default=list(DEFAULT_RESUMES), help="resume ids")
    parser.add_argument("--jobs", type=Path, default=DEFAULT_JOBS, help="JSON file of sample jobs")
    parser.add_argument("--describe", action="store_true", help="only show resume headlines and skills")
    args = parser.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))["jobs"]
    conn = connect()
    try:
        with conn.cursor() as cur:
            resumes = load_resumes(cur, args.resumes)
    finally:
        conn.close()
    if not resumes:
        print("No usable resume", file=sys.stderr)
        return 1
    if args.describe:
        describe(resumes, jobs)
        return 0

    from app.embed.model import Embedder

    settings = get_settings()
    print(f"Loading {settings.embedding_model}")
    embedder = Embedder(settings.embedding_model)
    resume_ids = [resume.id for resume in resumes]
    token_counts(
        embedder,
        {**{f"CV {r.id}": resume_text(PASSAGE_PREFIX, r) for r in resumes},
         **{job["key"]: build_job_text(PASSAGE_PREFIX, job) for job in jobs}},
    )

    results = []
    for variant in VARIANTS:
        resume_vectors = {r.id: embedder.embed(resume_text(variant.resume_prefix, r)) for r in resumes}
        scores: Dict[str, Dict[int, float]] = {}
        for job in jobs:
            job_vector = embedder.embed(build_job_text(variant.job_prefix, job))
            scores[job["key"]] = {
                r: sum(x * y for x, y in zip(job_vector, vector)) for r, vector in resume_vectors.items()
            }
        print_matrix(variant, scores, jobs, resume_ids)
        result = evaluate(variant, scores, jobs, resume_ids)
        results.append(result)
        margin = "n/a" if result.margin is None else f"{result.margin:+.4f}"
        print(f"  ranked right: job -> resumes {result.job_correct}/{result.job_pairs}, "
              f"resume -> jobs {result.resume_correct}/{result.resume_pairs}; margin {margin}\n")

    if all(result.pairs == 0 for result in results):
        print("No relevant pair is marked: fill relevantResumes in the jobs file to compare the variants")
        return 0
    print("Variant  job->resumes  resume->jobs  total     margin")
    for result in results:
        margin = "n/a" if result.margin is None else f"{result.margin:+.4f}"
        print(f"{result.variant.name:<8} {result.job_correct:>5}/{result.job_pairs:<6} "
              f"{result.resume_correct:>5}/{result.resume_pairs:<6} {result.correct:>4}/{result.pairs:<4} {margin:>9}")
    print(f"\nRule of decision Q1 picks variant {suggest(results).variant.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
