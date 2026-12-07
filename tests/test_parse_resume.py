import io
import json

import docx
import pytest

from app.errors import PermanentError, TransientError
from app.extract.dictionary import SkillDictionary
from app.extract.llm import LlmOutcome
from app.extract.schemas import LlmResumeResult
from app.queue import Job, JobLostError
from app.tasks.parse_resume import SKIPPED_DELETED, ParseResumeTask, analyse, save
from tests.fake_db import FakeConnection

SKILL_ROWS = [
    {"id": 1, "name": "Java", "normalized_name": "java"},
    {"id": 2, "name": "MySQL", "normalized_name": "mysql"},
    {"id": 3, "name": "Docker", "normalized_name": "docker"},
]


def resume_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("Nguyen Van A - Backend Developer - a@example.com - 0901 234 567")
    document.add_paragraph("Experience")
    document.add_paragraph("Backend Intern at Example Company, 06/2024 - now, building REST APIs.")
    document.add_paragraph("Skills")
    document.add_paragraph("Java, MySQL, Docker")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def dictionary() -> SkillDictionary:
    return SkillDictionary.from_rows([(r["id"], r["name"], r["normalized_name"]) for r in SKILL_ROWS], [])


def job(attempts=1, max_attempts=3):
    return Job(id="job-1", task_type="PARSE_RESUME", resume_id=7, attempts=attempts, max_attempts=max_attempts)


class FakeExtractor:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    def extract(self, text):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class FakeStorage:
    def __init__(self, content=None, error=None):
        self.content = content
        self.error = error
        self.keys = []

    def download(self, storage_key):
        self.keys.append(storage_key)
        if self.error:
            raise self.error
        return self.content


def llm_outcome():
    result = LlmResumeResult.model_validate(
        {"language": "en", "contact": {"fullName": "Nguyen Van A"}, "skills": ["Java", "Docker", "Kafka"]}
    )
    return LlmOutcome(result=result, attempts=1, warning=None, seconds=1.0, output_tokens=100)


# ---------------------------------------------------------------- analyse


def test_analyse_merges_dictionary_and_llm():
    analysis = analyse(resume_docx(), dictionary(), FakeExtractor(llm_outcome()), 15000, last_attempt=False)
    data = analysis.merged.data
    assert {s.skill_id: s.source for s in data.skills} == {1: "BOTH", 2: "DICTIONARY", 3: "BOTH"}
    assert data.unmatched_skills == []  # "Kafka" is not in the resume text, so it is dropped
    assert data.contact.email == "a@example.com"
    assert analysis.merged.confidence == 0.9
    assert "Backend Intern" in analysis.text


def test_llm_unavailable_is_retried_while_attempts_remain():
    extractor = FakeExtractor(TransientError("LLM_UNAVAILABLE", "timeout"))
    with pytest.raises(TransientError):
        analyse(resume_docx(), dictionary(), extractor, 15000, last_attempt=False)


def test_llm_unavailable_on_the_last_attempt_keeps_the_dictionary_result():
    extractor = FakeExtractor(TransientError("LLM_UNAVAILABLE", "timeout"))
    analysis = analyse(resume_docx(), dictionary(), extractor, 15000, last_attempt=True)
    assert analysis.llm is None
    assert "LLM_UNAVAILABLE" in analysis.merged.data.warnings
    assert analysis.merged.confidence == 0.5
    assert [s.skill_id for s in analysis.merged.data.skills] == [1, 2, 3]


def test_unreadable_file_is_permanent():
    with pytest.raises(PermanentError):
        analyse(b"not a resume", dictionary(), FakeExtractor(llm_outcome()), 15000, last_attempt=False)


# ---------------------------------------------------------------- save


def statement_target(sql):
    """``INSERT resume_skills``, ``UPDATE resumes``... for a recorded statement."""
    words = sql.split(" ")
    return f"{words[0]} {words[1] if words[0] == 'UPDATE' else words[2]}"


def test_save_writes_the_result_in_order():
    conn = FakeConnection()
    analysis = analyse(resume_docx(), dictionary(), FakeExtractor(llm_outcome()), 15000, last_attempt=False)
    embed_job_id = save(conn.cursor(), job(), 42, analysis)

    tables = [statement_target(sql) for sql, _ in conn.statements]
    assert tables == [
        "INSERT resume_extractions",
        "DELETE resume_skills",
        "INSERT resume_skills",
        "INSERT resume_skills",
        "INSERT resume_skills",
        "UPDATE resumes",
        "INSERT ai_processing_jobs",
        "UPDATE ai_processing_jobs",
    ]
    extraction_sql, extraction_params = conn.statements[0]
    assert "ON DUPLICATE KEY UPDATE" in extraction_sql
    resume_id, model_version_id, text, data_json, confidence = extraction_params
    assert (resume_id, model_version_id, confidence) == (7, 42, 0.9)
    assert text == analysis.text
    assert json.loads(data_json)["schemaVersion"] == 1
    assert [params for _, params in conn.sql("INSERT INTO resume_skills")] == [(7, 1, 0.95), (7, 2, 0.75), (7, 3, 0.95)]
    assert "parse_status = 'DONE'" in conn.sql("UPDATE resumes")[0][0]
    assert conn.sql("INSERT INTO ai_processing_jobs")[0][1] == (embed_job_id, 7, "EMBED_RESUME", "QUEUED")
    assert conn.sql("UPDATE ai_processing_jobs")[0][1][0] == "SUCCEEDED"


def test_save_fails_when_the_job_was_taken_away():
    conn = FakeConnection().on("UPDATE ai_processing_jobs", rowcount=0)
    analysis = analyse(resume_docx(), dictionary(), FakeExtractor(llm_outcome()), 15000, last_attempt=False)
    with pytest.raises(JobLostError):
        save(conn.cursor(), job(), 42, analysis)


# ---------------------------------------------------------------- run


def connection_with_resume(deleted_at=None, exists=True):
    resume = [{"storage_key": "resumes/7/cv.docx", "deleted_at": deleted_at}] if exists else []
    return (
        FakeConnection()
        .on("FROM resumes WHERE id", resume)
        .on("FROM skills", SKILL_ROWS)
        .on("FROM skill_aliases", [])
    )


def task(storage, extractor):
    return ParseResumeTask(storage, extractor, model_version_id=42, max_text_chars=15000)


def test_run_processes_a_resume():
    conn = connection_with_resume()
    storage = FakeStorage(resume_docx())
    summary = task(storage, FakeExtractor(llm_outcome())).run(conn, job())
    assert storage.keys == ["resumes/7/cv.docx"]
    assert summary.startswith("DONE, 3 skills, confidence 0.9, LLM 1 call(s), warnings LOW_TEXT, EMBED_RESUME ")
    assert conn.commits == 2 and conn.rollbacks == 0
    assert conn.sql("INSERT INTO resume_extractions")


def test_run_skips_a_deleted_resume():
    conn = connection_with_resume(deleted_at="2026-12-01 10:00:00")
    storage = FakeStorage(resume_docx())
    extractor = FakeExtractor(llm_outcome())
    assert task(storage, extractor).run(conn, job()) == "skipped, resume deleted"
    assert storage.keys == [] and extractor.calls == 0
    assert conn.sql("UPDATE ai_processing_jobs")[0][1] == ("SUCCEEDED", SKIPPED_DELETED, "job-1", "RUNNING")
    assert not conn.sql("UPDATE resumes")


def test_run_fails_permanently_when_the_resume_is_missing():
    conn = connection_with_resume(exists=False)
    with pytest.raises(PermanentError) as error:
        task(FakeStorage(resume_docx()), FakeExtractor(llm_outcome())).run(conn, job())
    assert error.value.code == "RESUME_NOT_FOUND"


def test_run_writes_nothing_when_the_download_fails():
    conn = connection_with_resume()
    storage = FakeStorage(error=TransientError("STORAGE_UNAVAILABLE", "ConnectionError"))
    with pytest.raises(TransientError):
        task(storage, FakeExtractor(llm_outcome())).run(conn, job())
    assert not conn.sql("INSERT")
