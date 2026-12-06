"""Shapes of the extraction data (see "Khung dữ liệu" in docs/plan-giai-doan-5.md and the contract in recruitment-be).

Two layers:

- ``LlmResumeResult`` is what the LLM must return. Its JSON schema is passed to Ollama as ``format``, so the
  model can only produce JSON of this shape. Every field is optional: a resume rarely has all of them.
- ``ExtractedData`` is what is stored in ``resume_extractions.extracted_data`` and returned by recruitment-be to
  the candidate: the LLM fields plus what Python computes (skill ids, total experience, warnings).

There are no free-text descriptions (summary, job or project descriptions): writing them out is the slowest
part of the answer on CPU and invites the model to paraphrase, and the full text is kept in
``resume_extractions.extracted_text`` anyway.

JSON keys are camelCase, as in the contract; Python attributes are snake_case. Always dump with
``by_alias=True``. Adding or removing a field means raising ``SCHEMA_VERSION`` and the prompt version.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

SCHEMA_VERSION = 1

_NULL_WORDS = frozenset({"", "null", "none", "n/a", "na", "-", "unknown"})
MAX_SHORT_TEXT_CHARS = 80
"""Longer names, titles and roles are descriptions the model put in the wrong field; they become null."""


class _Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

    @field_validator("*", mode="before")
    @classmethod
    def _null_words_to_none(cls, value):
        """Small models sometimes write the text "null" or "N/A" instead of JSON null."""
        if isinstance(value, str):
            value = value.strip()
            return None if value.lower() in _NULL_WORDS else value
        return value


def _short_or_none(value: Optional[str]) -> Optional[str]:
    return value if value is None or len(value) <= MAX_SHORT_TEXT_CHARS else None


# ---------------------------------------------------------------- returned by the LLM


class Contact(_Model):
    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None


class Education(_Model):
    school: Optional[str] = None
    degree: Optional[str] = None
    major: Optional[str] = None
    start_year: Optional[int] = None
    end_year: Optional[int] = None
    gpa: Optional[str] = None


class Experience(_Model):
    company: Optional[str] = None
    title: Optional[str] = None
    start_date: Optional[str] = None
    """``YYYY-MM`` (the prompt asks for it; ``app.extract.merge`` tidies other forms)."""
    end_date: Optional[str] = None
    """``YYYY-MM``, or null while the job is current."""
    is_current: bool = False

    @field_validator("company", "title")
    @classmethod
    def _short(cls, value: Optional[str]) -> Optional[str]:
        return _short_or_none(value)


class Project(_Model):
    name: Optional[str] = None
    role: Optional[str] = None
    technologies: List[str] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def _short(cls, value: Optional[str]) -> Optional[str]:
        return _short_or_none(value)


class Certification(_Model):
    name: Optional[str] = None
    issuer: Optional[str] = None
    year: Optional[int] = None


class Award(_Model):
    name: Optional[str] = None
    issuer: Optional[str] = None
    year: Optional[int] = None


class Language(_Model):
    name: Optional[str] = None
    level: Optional[str] = None


class LlmResumeResult(_Model):
    language: Optional[str] = None
    """ISO 639-1 code of the main language of the resume, such as ``vi`` or ``en``."""
    contact: Contact = Field(default_factory=Contact)
    headline: Optional[str] = None
    education: List[Education] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)
    certifications: List[Certification] = Field(default_factory=list)
    awards: List[Award] = Field(default_factory=list)
    languages: List[Language] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    """Skills exactly as written in the resume; mapped to skill ids by Python."""


def llm_json_schema() -> dict:
    """The JSON schema passed to Ollama's ``format``, with camelCase keys.

    Every property is listed as required, with null allowed where the field is optional: a grammar-constrained
    model then always writes every key, which keeps small models from stopping early or skipping sections.
    Pydantic still accepts missing keys when validating, so the defaults above stay in force.
    """
    schema = LlmResumeResult.model_json_schema(by_alias=True)
    _require_all(schema)
    for definition in schema.get("$defs", {}).values():
        _require_all(definition)
    return schema


def _require_all(schema: dict) -> None:
    properties = schema.get("properties")
    if properties:
        schema["required"] = list(properties)


# ---------------------------------------------------------------- stored in resume_extractions


class ResumeSkill(_Model):
    skill_id: int
    name: str
    """Display name from the dictionary (``skills.name``)."""
    matched_text: str
    """The text that matched: as written by the LLM, or the normalized dictionary key."""
    confidence: float
    source: str
    """``LLM``, ``DICTIONARY`` or ``BOTH``."""


class ExtractedData(_Model):
    schema_version: int = SCHEMA_VERSION
    language: Optional[str] = None
    contact: Contact = Field(default_factory=Contact)
    headline: Optional[str] = None
    education: List[Education] = Field(default_factory=list)
    experience: List[Experience] = Field(default_factory=list)
    projects: List[Project] = Field(default_factory=list)
    certifications: List[Certification] = Field(default_factory=list)
    awards: List[Award] = Field(default_factory=list)
    languages: List[Language] = Field(default_factory=list)
    total_experience_months: Optional[int] = None
    """Months of work, overlapping jobs counted once; null when no job has readable dates."""
    skills: List[ResumeSkill] = Field(default_factory=list)
    unmatched_skills: List[str] = Field(default_factory=list)
    """Skills found by the LLM that are not in the dictionary."""
    warnings: List[str] = Field(default_factory=list)

    def to_json_dict(self) -> dict:
        """The camelCase dict stored as ``extracted_data``."""
        return self.model_dump(mode="json", by_alias=True)
