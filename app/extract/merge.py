"""Combining the LLM answer with the dictionary matches into the ``extracted_data`` that is stored.

What Python adds on top of the LLM (see the contract in recruitment-be):

- skills mapped to dictionary ids, with ``source`` and ``confidence``; the rest goes to ``unmatchedSkills``;
- email and phone found with regular expressions, which win over the LLM;
- ``totalExperienceMonths`` computed from the job dates, overlapping jobs counted once;
- ``warnings`` and the confidence of the whole extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, Iterable, List, Optional, Tuple

from app.extract.dictionary import DictionaryMatch, SkillDictionary, SkillEntry
from app.extract.llm import LlmOutcome
from app.extract.schemas import Contact, ExtractedData, Experience, LlmResumeResult, ResumeSkill
from app.normalize import normalize

SOURCE_LLM = "LLM"
SOURCE_DICTIONARY = "DICTIONARY"
SOURCE_BOTH = "BOTH"

CONFIDENCE_BOTH = 0.95
CONFIDENCE_LLM_ONLY = 0.8
CONFIDENCE_DICTIONARY_IN_SKILLS = 0.75
CONFIDENCE_DICTIONARY_ELSEWHERE = 0.6

EXTRACTION_CONFIDENCE_FIRST_TRY = 0.9
EXTRACTION_CONFIDENCE_RETRIED = 0.8
EXTRACTION_CONFIDENCE_DICTIONARY_ONLY = 0.5
TRUNCATED_FACTOR = 0.9

WARNING_TRUNCATED = "TRUNCATED"
WARNING_LOW_TEXT = "LOW_TEXT"
WARNING_LLM_UNAVAILABLE = "LLM_UNAVAILABLE"

LOW_TEXT_CHARS = 300
"""Fewer non-space characters than this: probably a resume made mostly of images; flagged ``LOW_TEXT``."""

MAX_SKILL_CHARS = 50
MAX_SKILL_WORDS = 5
"""LLM "skills" longer than this are sentences, not skill names, and are dropped."""

_COMPOUND_SEPARATORS = re.compile(r"[/()\[\],;]")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# Vietnamese numbers: 0 or +84 followed by 9 or 10 digits, with single spaces, dots or dashes between digits.
_PHONE = re.compile(r"(?<![\w+])(\(\+84\)|\+84|0)[\s.\-]?(\d(?:[\s.\-]?\d){8,9})(?!\d)")

_MIN_PHONE_DIGITS = 8
_MAX_PHONE_DIGITS = 15

_CURRENT_WORDS = frozenset(
    {"present", "now", "current", "currently", "today", "hien tai", "hien nay", "nay", "den nay", "con lam"}
)
_YEAR_MONTH = re.compile(r"^(\d{4})\s*[-/.]\s*(\d{1,2})$")
_MONTH_YEAR = re.compile(r"^(\d{1,2})\s*[-/.]\s*(\d{4})$")
_YEAR = re.compile(r"^(\d{4})$")


@dataclass(frozen=True)
class MergeResult:
    data: ExtractedData
    confidence: float
    """Confidence of the whole extraction, stored in ``resume_extractions.confidence``."""


def merge(
    text: str,
    truncated: bool,
    matches: Iterable[DictionaryMatch],
    dictionary: SkillDictionary,
    llm: Optional[LlmOutcome],
    today: Optional[date] = None,
) -> MergeResult:
    """Builds ``extracted_data`` for one resume.

    ``llm`` is None when the LLM could not be reached (the ``LLM_UNAVAILABLE`` fallback); its ``result`` is
    None when every answer was invalid. In both cases only the dictionary and the regular expressions are used.
    """
    today = today or date.today()
    result: Optional[LlmResumeResult] = llm.result if llm is not None else None

    warnings: List[str] = []
    if truncated:
        warnings.append(WARNING_TRUNCATED)
    if len(re.sub(r"\s", "", text)) < LOW_TEXT_CHARS:
        warnings.append(WARNING_LOW_TEXT)
    if llm is None:
        warnings.append(WARNING_LLM_UNAVAILABLE)
    elif result is None and llm.warning:
        warnings.append(llm.warning)

    skills, unmatched = merge_skills(matches, result.skills if result else [], dictionary, text)
    data = ExtractedData(warnings=warnings, skills=skills, unmatched_skills=unmatched)
    if result is not None:
        experience = [tidy_experience(item) for item in result.experience]
        data = data.model_copy(
            update={
                "language": result.language,
                "contact": result.contact,
                "headline": result.headline,
                "education": result.education,
                "experience": experience,
                "projects": result.projects,
                "certifications": result.certifications,
                "awards": result.awards,
                "languages": result.languages,
                "total_experience_months": total_experience_months(experience, today),
            }
        )
    data = data.model_copy(update={"contact": _contact_with_regex(data.contact, text)})
    return MergeResult(data=data, confidence=_extraction_confidence(llm, truncated))


# ---------------------------------------------------------------- skills


def merge_skills(
    matches: Iterable[DictionaryMatch],
    llm_skills: Iterable[str],
    dictionary: SkillDictionary,
    text: str,
) -> Tuple[List[ResumeSkill], List[str]]:
    """Dictionary matches and LLM skills as one list (dictionary order first), plus unmatched LLM skills.

    An LLM skill whose normalized form does not appear in the normalized resume text is dropped: the model
    was asked to copy skills as written, so such an item is invented or rephrased.
    """
    normalized_text = normalize(text)
    found: Dict[int, dict] = {}
    for match in matches:
        found[match.skill_id] = {"name": match.name, "match": match, "llm_text": None}

    unmatched: List[str] = []
    unmatched_keys = set()

    def add_unmatched(skill_text: str) -> None:
        key = normalize(skill_text)
        if key not in unmatched_keys:
            unmatched_keys.add(key)
            unmatched.append(skill_text)

    for raw in llm_skills:
        skill_text = _clean_skill(raw)
        if skill_text is None or normalize(skill_text) not in normalized_text:
            continue
        resolved = _resolve_skill(skill_text, dictionary)
        if resolved is None:
            add_unmatched(skill_text)
            continue
        for part_text, entry in resolved:
            if entry is None:
                add_unmatched(part_text)
                continue
            item = found.setdefault(entry.skill_id, {"name": entry.name, "match": None, "llm_text": None})
            if item["llm_text"] is None:
                item["llm_text"] = part_text

    skills = []
    for skill_id, item in found.items():
        match: Optional[DictionaryMatch] = item["match"]
        llm_text: Optional[str] = item["llm_text"]
        if match is not None and llm_text is not None:
            source, confidence = SOURCE_BOTH, CONFIDENCE_BOTH
        elif llm_text is not None:
            source, confidence = SOURCE_LLM, CONFIDENCE_LLM_ONLY
        else:
            source = SOURCE_DICTIONARY
            confidence = CONFIDENCE_DICTIONARY_IN_SKILLS if match.in_skills_section else CONFIDENCE_DICTIONARY_ELSEWHERE
        skills.append(
            ResumeSkill(
                skill_id=skill_id,
                name=item["name"],
                matched_text=llm_text if llm_text is not None else match.matched_text,
                confidence=confidence,
                source=source,
            )
        )
    return skills, unmatched


def _resolve_skill(
    skill_text: str, dictionary: SkillDictionary
) -> Optional[List[Tuple[str, Optional[SkillEntry]]]]:
    """Dictionary entries for one LLM skill, or None when nothing in it is in the dictionary.

    A compound item such as "Java (Spring Boot)", "Git/GitHub" or "C/C++" that is not a dictionary key itself is
    split on slashes, brackets and commas; when at least one part is a known skill, each part is returned on
    its own (unknown parts with None). Items like "UI/UX Design", where no part is known, stay whole.
    """
    entry = dictionary.lookup(skill_text)
    if entry is not None:
        return [(skill_text, entry)]
    parts = [part for part in (_clean_skill(piece) for piece in _COMPOUND_SEPARATORS.split(skill_text)) if part]
    if len(parts) < 2:
        return None
    resolved = [(part, dictionary.lookup(part)) for part in parts]
    if all(part_entry is None for _, part_entry in resolved):
        return None
    return resolved


def _clean_skill(raw: str) -> Optional[str]:
    skill_text = " ".join((raw or "").split()).strip(" ,;:-•*·")
    if not skill_text or len(skill_text) > MAX_SKILL_CHARS or len(skill_text.split()) > MAX_SKILL_WORDS:
        return None
    return skill_text


# ---------------------------------------------------------------- contact


def find_email(text: str) -> Optional[str]:
    match = _EMAIL.search(text)
    return match.group(0) if match else None


def find_phone(text: str) -> Optional[str]:
    """The first Vietnamese phone number in the text, as digits starting with 0 (``+84`` becomes ``0``)."""
    match = _PHONE.search(text)
    if match is None:
        return None
    return "0" + re.sub(r"\D", "", match.group(2))


def normalize_llm_phone(value: str) -> Optional[str]:
    """A phone number returned by the LLM, in the stored form, or None when it does not look like one.

    A Vietnamese number becomes digits starting with 0, like ``find_phone``. Any other value with 8 to 15
    digits keeps only its digits and a leading ``+`` (``123-456-7890`` -> ``1234567890``), so every stored
    phone has the same shape.
    """
    value = value.strip()
    vietnamese = _PHONE.fullmatch(value)
    if vietnamese is not None:
        return "0" + re.sub(r"\D", "", vietnamese.group(2))
    digits = re.sub(r"\D", "", value)
    if not _MIN_PHONE_DIGITS <= len(digits) <= _MAX_PHONE_DIGITS:
        return None
    return ("+" if value.startswith("+") else "") + digits


def _contact_with_regex(contact: Contact, text: str) -> Contact:
    """Email and phone found in the text win; otherwise the LLM values are kept only if they look valid
    (a small model sometimes returns the website as the email)."""
    email = find_email(text)
    if email is None and contact.email and _EMAIL.fullmatch(contact.email.strip()):
        email = contact.email.strip()
    phone = find_phone(text)
    if phone is None and contact.phone:
        phone = normalize_llm_phone(contact.phone)
    return contact.model_copy(update={"email": email, "phone": phone})


# ---------------------------------------------------------------- experience


def parse_month(value: Optional[str]) -> Optional[Tuple[int, int]]:
    """``(year, month)`` from ``YYYY-MM``, ``MM/YYYY`` or ``YYYY`` (January); None when unreadable."""
    if not value:
        return None
    value = value.strip()
    for pattern, year_group, month_group in ((_YEAR_MONTH, 1, 2), (_MONTH_YEAR, 2, 1)):
        found = pattern.match(value)
        if found:
            year, month = int(found.group(year_group)), int(found.group(month_group))
            return (year, month) if 1 <= month <= 12 and 1900 <= year <= 2100 else None
    found = _YEAR.match(value)
    if found and 1900 <= int(found.group(1)) <= 2100:
        return int(found.group(1)), 1
    return None


def is_current_word(value: Optional[str]) -> bool:
    return bool(value) and normalize(value).strip(" .") in _CURRENT_WORDS


def tidy_experience(item: Experience) -> Experience:
    """Dates rewritten as ``YYYY-MM`` when readable; "Present" and the like become ``endDate = null``."""
    start = parse_month(item.start_date)
    end = parse_month(item.end_date)
    update = {}
    if start is not None:
        update["start_date"] = _format_month(start)
    if end is not None:
        update["end_date"] = _format_month(end)
        update["is_current"] = False
    elif is_current_word(item.end_date):
        update["end_date"] = None
        update["is_current"] = True
    elif item.is_current:
        update["end_date"] = None
    return item.model_copy(update=update)


def total_experience_months(experience: List[Experience], today: date) -> Optional[int]:
    """Months covered by the jobs, both the first and the last month counted; overlaps counted once.

    A current job runs to this month; dates after this month are cut to it. Jobs without a readable start, or
    without a readable end while not current, are left out. Returns None when there are jobs but none could
    be used, and 0 when there are no jobs.
    """
    if not experience:
        return 0
    now = today.year * 12 + today.month - 1
    spans = []
    for item in experience:
        start = parse_month(item.start_date)
        end = parse_month(item.end_date)
        if start is None:
            continue
        start_index = start[0] * 12 + start[1] - 1
        if end is not None:
            end_index = end[0] * 12 + end[1] - 1
        elif item.is_current:
            end_index = now
        else:
            continue
        end_index = min(end_index, now)
        if start_index <= end_index:
            spans.append((start_index, end_index))
    if not spans:
        return None
    spans.sort()
    total = 0
    current_start, current_end = spans[0]
    for start_index, end_index in spans[1:]:
        if start_index <= current_end:
            current_end = max(current_end, end_index)
        else:
            total += current_end - current_start + 1
            current_start, current_end = start_index, end_index
    return total + current_end - current_start + 1


def _format_month(value: Tuple[int, int]) -> str:
    return f"{value[0]:04d}-{value[1]:02d}"


# ---------------------------------------------------------------- confidence


def _extraction_confidence(llm: Optional[LlmOutcome], truncated: bool) -> float:
    if llm is None or llm.result is None:
        confidence = EXTRACTION_CONFIDENCE_DICTIONARY_ONLY
    elif llm.attempts == 1:
        confidence = EXTRACTION_CONFIDENCE_FIRST_TRY
    else:
        confidence = EXTRACTION_CONFIDENCE_RETRIED
    if truncated:
        confidence *= TRUNCATED_FACTOR
    return round(confidence, 2)
