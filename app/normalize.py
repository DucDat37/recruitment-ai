"""Python twin of ``SkillNormalizer`` in recruitment-be.

Skill names and aliases are stored in the normalized form produced by the Java class, so text from resumes
and skill names returned by the LLM must be normalized the same way before they are compared. Keep the two
implementations in step: the tests reuse the examples of ``SkillNormalizerTest``.
"""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Removes Vietnamese diacritics, lowercases the text and collapses runs of whitespace.

    For example ``"  Giao  tiếp "`` becomes ``"giao tiep"`` and ``"C++"`` stays ``"c++"``.

    One deliberate difference from Java: any Unicode whitespace (such as the non-breaking spaces common in
    PDF text) counts as whitespace here, where Java only collapses ASCII whitespace. Normalized skill names
    never contain such characters, so lookups give the same result.
    """
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.category(ch).startswith("M"))
    # "đ" is a separate letter, not "d" plus a combining mark, so NFD does not strip it
    ascii_text = without_marks.replace("đ", "d").replace("Đ", "d")
    return _WHITESPACE.sub(" ", ascii_text.lower().strip())
