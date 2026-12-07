"""PARSE_RESUME (UC-20): reads a resume file and stores its extracted data and skills.

Steps: read the ``resumes`` row, download the file from Cloudinary, extract the text, match the skill
dictionary, ask the LLM, merge, then write everything in one transaction together with the job's success
and a new ``EMBED_RESUME`` job.

When Ollama cannot answer, the job is retried; on its last attempt the dictionary result is stored with the
warning ``LLM_UNAVAILABLE`` instead of failing (see the contract in recruitment-be).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from pymysql.connections import Connection

from app.db import transaction
from app.errors import PermanentError, TransientError
from app.extract.dictionary import SkillDictionary
from app.extract.llm import LlmExtractor, LlmOutcome
from app.extract.merge import MergeResult, merge
from app.extract.text import extract_text
from app.queue import EMBED_RESUME, Job, enqueue, succeed
from app.storage import ResumeStorage

SKIPPED_DELETED = "Skipped: resume deleted"


@dataclass(frozen=True)
class Analysis:
    text: str
    merged: MergeResult
    llm: Optional[LlmOutcome]
    """None when the LLM could not be reached on the last attempt."""


class ParseResumeTask:
    def __init__(
        self,
        storage: ResumeStorage,
        extractor: LlmExtractor,
        model_version_id: int,
        max_text_chars: int,
    ) -> None:
        self._storage = storage
        self._extractor = extractor
        self._model_version_id = model_version_id
        self._max_text_chars = max_text_chars

    def run(self, conn: Connection, job: Job) -> str:
        """Processes one job and returns a short summary for the log (no resume content)."""
        if job.resume_id is None:
            raise PermanentError("RESUME_NOT_FOUND", "the job has no resume_id")
        with transaction(conn) as cur:
            cur.execute("SELECT storage_key, deleted_at FROM resumes WHERE id = %s", (job.resume_id,))
            resume = cur.fetchone()
            if resume is None:
                raise PermanentError("RESUME_NOT_FOUND", f"no resume {job.resume_id}")
            if resume["deleted_at"] is not None:
                succeed(cur, job, SKIPPED_DELETED)
                return "skipped, resume deleted"
            dictionary = SkillDictionary.load(cur)

        content = self._storage.download(resume["storage_key"])
        analysis = analyse(content, dictionary, self._extractor, self._max_text_chars, job.is_last_attempt)

        with transaction(conn) as cur:
            embed_job_id = save(cur, job, self._model_version_id, analysis)
        data = analysis.merged.data
        llm = f"{analysis.llm.attempts} call(s)" if analysis.llm is not None else "unavailable"
        warnings = ",".join(data.warnings) or "none"
        return (
            f"DONE, {len(data.skills)} skills, confidence {analysis.merged.confidence}, LLM {llm}, "
            f"warnings {warnings}, EMBED_RESUME {embed_job_id}"
        )


def analyse(
    content: bytes,
    dictionary: SkillDictionary,
    extractor: LlmExtractor,
    max_text_chars: int,
    last_attempt: bool,
) -> Analysis:
    """Text, dictionary matches and LLM result merged into ``extracted_data``.

    Raises PermanentError for unreadable files and TransientError when the LLM is unavailable, unless this is
    the job's last attempt: the dictionary result is then used with ``LLM_UNAVAILABLE``.
    """
    extracted = extract_text(content, max_text_chars)
    matches = dictionary.find_in_text(extracted.text)
    outcome: Optional[LlmOutcome]
    try:
        outcome = extractor.extract(extracted.text)
    except TransientError:
        if not last_attempt:
            raise
        outcome = None
    merged = merge(extracted.text, extracted.truncated, matches, dictionary, outcome)
    return Analysis(text=extracted.text, merged=merged, llm=outcome)


def save(cur, job: Job, model_version_id: int, analysis: Analysis) -> str:
    """Writes the result inside the caller's transaction and returns the id of the new EMBED_RESUME job."""
    resume_id = job.resume_id
    data = analysis.merged.data
    cur.execute(
        "INSERT INTO resume_extractions (resume_id, model_version_id, extracted_text, extracted_data, confidence) "
        "VALUES (%s, %s, %s, %s, %s) "
        "ON DUPLICATE KEY UPDATE extracted_text = VALUES(extracted_text), extracted_data = VALUES(extracted_data), "
        "confidence = VALUES(confidence), created_at = NOW(6)",
        (
            resume_id,
            model_version_id,
            analysis.text,
            json.dumps(data.to_json_dict(), ensure_ascii=False),
            analysis.merged.confidence,
        ),
    )
    cur.execute("DELETE FROM resume_skills WHERE resume_id = %s", (resume_id,))
    if data.skills:
        cur.executemany(
            "INSERT INTO resume_skills (resume_id, skill_id, confidence) VALUES (%s, %s, %s)",
            [(resume_id, skill.skill_id, skill.confidence) for skill in data.skills],
        )
    cur.execute("UPDATE resumes SET parse_status = 'DONE' WHERE id = %s", (resume_id,))
    embed_job_id = enqueue(cur, EMBED_RESUME, resume_id)
    succeed(cur, job)
    return embed_job_id
