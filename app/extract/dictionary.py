"""Finding skills from the dictionary (tables ``skills`` and ``skill_aliases``) in resume text.

Every comparison uses normalized text (see ``app.normalize``), the form in which recruitment-be stores skill
names and aliases. Matching respects token boundaries while keeping the symbols that belong to skill names,
so ``java`` does not match inside ``javascript``, ``c`` does not match inside ``c++`` and ``js`` does not
match inside ``node.js``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Pattern, Tuple

from app.normalize import normalize

# Keys that are also ordinary words or too short to trust: they only count inside the skills section.
AMBIGUOUS_KEYS = frozenset(
    {
        "go", "node", "express", "oracle", "spring", "swift", "rust", "dart", "ruby", "scala", "julia",
        "excel", "word", "access", "office", "react",
    }
)
"""Words that commonly appear in resume prose with another meaning. Keys of two characters or fewer
(``c``, ``r``, ``js``, ``ts``, ``py``...) are treated as ambiguous as well."""

# Section heading keywords, already normalized. A short line is a heading when it starts with a keyword
# ("Kinh nghiệm làm việc", "Skills:") or, for lines of up to three words, when its last word starts with the
# keyword's last word ("Work experience", "Soft skills"). Skill headings are checked first, so "Programming
# languages" opens the skills section while "Languages" alone (foreign languages) closes it.
_SKILL_HEADINGS = (
    "ky nang", "skill", "technical", "technolog", "tech stack", "cong nghe", "cong cu", "tools",
    "chuyen mon", "competenc", "nang luc", "programming language", "ngon ngu lap trinh",
)
_OTHER_HEADINGS = (
    "kinh nghiem", "experience", "qua trinh", "employment", "work history", "hoc van", "education",
    "dao tao", "du an", "project", "chung chi", "certificat", "giai thuong", "award", "thanh tich",
    "achievement", "hoat dong", "activit", "muc tieu", "objective", "career goal", "summary", "gioi thieu",
    "about me", "profile", "so thich", "interest", "hobb", "thong tin ca nhan", "thong tin lien he",
    "contact", "lien he", "reference", "nguoi tham chieu", "ngoai ngu", "language",
)
_MAX_HEADING_WORDS_FOR_SUFFIX = 3

# A label such as "Tech: React, Node" or "Công cụ: Git" marks a line as a list of skills even outside the
# skills section (typical in project descriptions).
_SKILL_LABEL = re.compile(
    r"(?:^|[^a-z0-9])(?:tech|tech stack|technolog(?:y|ies)|cong nghe|cong cu|tools?|skills?|ky nang|"
    r"framework|frameworks|ngon ngu)\s*:"
)
_MAX_HEADING_CHARS = 40
_MAX_HEADING_WORDS = 5

_TOKEN_CHARS = "a-z0-9+#"


@dataclass(frozen=True)
class SkillEntry:
    skill_id: int
    name: str
    """Display name from ``skills.name``."""


@dataclass(frozen=True)
class DictionaryMatch:
    skill_id: int
    name: str
    matched_text: str
    """The normalized key (skill name or alias) found in the text."""
    in_skills_section: bool
    occurrences: int


class SkillDictionary:
    """Normalized skill names and aliases mapped to skills."""

    def __init__(self, keys: Dict[str, SkillEntry]) -> None:
        self._keys = keys
        # Longer keys first so that "spring boot" wins over "spring" in the same place.
        self._patterns: List[Tuple[str, Pattern[str]]] = [
            (key, _key_pattern(key)) for key in sorted(keys, key=len, reverse=True)
        ]

    @classmethod
    def from_rows(
        cls,
        skills: Iterable[Tuple[int, str, str]],
        aliases: Iterable[Tuple[int, str]] = (),
    ) -> "SkillDictionary":
        """Builds the dictionary from ``(id, name, normalized_name)`` and ``(skill_id, alias)`` rows.

        Keys are normalized again, which changes nothing for rows written by recruitment-be. A skill name
        wins over an alias with the same key.
        """
        entries: Dict[int, SkillEntry] = {}
        keys: Dict[str, SkillEntry] = {}
        for skill_id, name, normalized_name in skills:
            entry = SkillEntry(skill_id=int(skill_id), name=name)
            entries[entry.skill_id] = entry
            key = normalize(normalized_name or name)
            if key:
                keys[key] = entry
        for skill_id, alias in aliases:
            entry = entries.get(int(skill_id))
            key = normalize(alias)
            if entry is not None and key and key not in keys:
                keys[key] = entry
        return cls(keys)

    @classmethod
    def load(cls, cursor) -> "SkillDictionary":
        """Reads the dictionary with a DictCursor from ``app.db``."""
        cursor.execute("SELECT id, name, normalized_name FROM skills")
        skills = [(row["id"], row["name"], row["normalized_name"]) for row in cursor.fetchall()]
        cursor.execute("SELECT skill_id, alias FROM skill_aliases")
        aliases = [(row["skill_id"], row["alias"]) for row in cursor.fetchall()]
        return cls.from_rows(skills, aliases)

    def __len__(self) -> int:
        return len(self._keys)

    def lookup(self, skill_text: str) -> Optional[SkillEntry]:
        """The skill whose name or alias equals ``skill_text`` once normalized (used for LLM output)."""
        return self._keys.get(normalize(skill_text))

    def find_in_text(self, text: str) -> List[DictionaryMatch]:
        """Skills mentioned in a resume, in order of first appearance.

        Ambiguous keys (see AMBIGUOUS_KEYS) only count inside the skills section.
        """
        found: Dict[int, dict] = {}
        for line_no, (line, in_skills) in enumerate(_lines_with_sections(text)):
            for key, entry, _start in self._matches_in_line(line):
                if _is_ambiguous(key) and not in_skills:
                    continue
                item = found.get(entry.skill_id)
                if item is None:
                    found[entry.skill_id] = {
                        "entry": entry,
                        "key": key,
                        "in_skills": in_skills,
                        "count": 1,
                        "first": line_no,
                    }
                else:
                    item["count"] += 1
                    item["in_skills"] = item["in_skills"] or in_skills
        ordered = sorted(found.values(), key=lambda item: item["first"])
        return [
            DictionaryMatch(
                skill_id=item["entry"].skill_id,
                name=item["entry"].name,
                matched_text=item["key"],
                in_skills_section=item["in_skills"],
                occurrences=item["count"],
            )
            for item in ordered
        ]

    def _matches_in_line(self, line: str) -> List[Tuple[str, SkillEntry, int]]:
        """Non-overlapping key matches in one normalized line; a longer key hides shorter ones inside it."""
        taken: List[Tuple[int, int]] = []
        result: List[Tuple[str, SkillEntry, int]] = []
        for key, pattern in self._patterns:
            if key not in line:
                continue
            for match in pattern.finditer(line):
                start, end = match.span()
                if any(start < t_end and t_start < end for t_start, t_end in taken):
                    continue
                taken.append((start, end))
                result.append((key, self._keys[key], start))
        result.sort(key=lambda item: item[2])
        return result


def _key_pattern(key: str) -> Pattern[str]:
    # Not preceded by a token character or a dot ("js" must not match in "node.js"); not followed by a token
    # character, nor by a dot that continues a word (a dot ending the sentence is fine).
    return re.compile(rf"(?<![{_TOKEN_CHARS}.]){re.escape(key)}(?![{_TOKEN_CHARS}])(?!\.[a-z0-9])")


def _is_ambiguous(key: str) -> bool:
    return len(key) <= 2 or key in AMBIGUOUS_KEYS


def _lines_with_sections(text: str) -> List[Tuple[str, bool]]:
    """Normalized non-empty lines, each with whether it lies in a skills section (heading included) or is
    itself a labelled skill list."""
    result: List[Tuple[str, bool]] = []
    in_skills = False
    for raw_line in text.split("\n"):
        line = normalize(raw_line)
        if not line:
            continue
        heading = _heading_kind(line)
        if heading == "skills":
            in_skills = True
        elif heading == "other":
            in_skills = False
        result.append((line, in_skills or _SKILL_LABEL.search(line) is not None))
    return result


def _heading_kind(line: str) -> Optional[str]:
    candidate = line.strip(" :-|•*#.0123456789").strip()
    words = candidate.split()
    if not candidate or len(candidate) > _MAX_HEADING_CHARS or len(words) > _MAX_HEADING_WORDS:
        return None
    if _matches_heading(candidate, words, _SKILL_HEADINGS):
        return "skills"
    if _matches_heading(candidate, words, _OTHER_HEADINGS):
        return "other"
    return None


def _matches_heading(candidate: str, words: List[str], keywords: Tuple[str, ...]) -> bool:
    for keyword in keywords:
        if candidate.startswith(keyword):
            return True
        if len(words) <= _MAX_HEADING_WORDS_FOR_SUFFIX and len(words) > 1:
            keyword_words = keyword.split()
            tail = words[-len(keyword_words):]
            if len(tail) == len(keyword_words) and " ".join(tail[:-1]) == " ".join(keyword_words[:-1]) \
                    and tail[-1].startswith(keyword_words[-1]):
                return True
    return False
