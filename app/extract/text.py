"""Plain text from resume files (PDF and DOCX).

The file type is detected from the content, the same way recruitment-be does it, never from the name.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Optional

from app.errors import PermanentError

MIN_TEXT_CHARS = 50
"""Below this many non-space characters the file is treated as a scanned image without a text layer."""


class ResumeFileType(Enum):
    PDF = "pdf"
    DOCX = "docx"


@dataclass(frozen=True)
class ExtractedText:
    text: str
    file_type: ResumeFileType
    truncated: bool


def detect_type(content: bytes) -> Optional[ResumeFileType]:
    """PDF when the content starts with ``%PDF-``; DOCX when it is a ZIP holding ``word/document.xml``."""
    if content.startswith(b"%PDF-"):
        return ResumeFileType.PDF
    if content.startswith(b"PK"):
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                if "word/document.xml" in archive.namelist():
                    return ResumeFileType.DOCX
        except zipfile.BadZipFile:
            return None
    return None


def extract_text(content: bytes, max_chars: int) -> ExtractedText:
    """Extracts and tidies the text of a resume, cut to ``max_chars`` characters.

    Raises PermanentError with code ``UNSUPPORTED_FILE``, ``UNREADABLE_FILE``, ``ENCRYPTED_PDF`` or ``NO_TEXT``.
    """
    file_type = detect_type(content)
    if file_type is None:
        raise PermanentError("UNSUPPORTED_FILE", "not a PDF or DOCX file")
    raw = _pdf_text(content) if file_type is ResumeFileType.PDF else _docx_text(content)
    text = tidy(raw)
    if len(re.sub(r"\s", "", text)) < MIN_TEXT_CHARS:
        raise PermanentError("NO_TEXT", "the file has no text layer (scanned image?)")
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return ExtractedText(text=text, file_type=file_type, truncated=truncated)


def tidy(text: str) -> str:
    """Removes control characters, trailing spaces and runs of blank lines; keeps line breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------- PDF


def _pdf_text(content: bytes) -> str:
    import pymupdf

    try:
        document = pymupdf.open(stream=content, filetype="pdf")
    except Exception as ex:  # noqa: BLE001 - MuPDF raises several error types for broken files
        raise PermanentError("UNREADABLE_FILE", f"cannot open PDF ({ex.__class__.__name__})") from ex
    try:
        if document.needs_pass:
            raise PermanentError("ENCRYPTED_PDF", "the PDF is password protected")
        return "\n\n".join(_page_text(page) for page in document)
    except PermanentError:
        raise
    except Exception as ex:  # noqa: BLE001
        raise PermanentError("UNREADABLE_FILE", f"cannot read PDF ({ex.__class__.__name__})") from ex
    finally:
        document.close()


_COLUMN_GAP = 2.0
"""Points of tolerance when deciding whether a block lies left or right of a column split."""
_MIN_BLOCKS_PER_COLUMN = 3


def _page_text(page) -> str:
    """Text of one page in reading order.

    The order of text in a PDF file follows how the file was produced, not how the page reads; Canva exports
    in particular store sections in seemingly random order. Blocks are therefore re-ordered by position: top
    to bottom, or column by column when the page has two columns (a sidebar layout).
    """
    blocks = [
        (b[0], b[1], b[2], b[3], b[4])
        for b in page.get_text("blocks")
        if b[6] == 0 and b[4].strip()
    ]
    return "\n".join(text.strip("\n") for *_, text in _reading_order(blocks, page.rect.width))


def _reading_order(blocks, page_width: float):
    """Blocks ``(x0, y0, x1, y1, text)`` sorted for reading; see _page_text."""
    by_position = sorted(blocks, key=lambda b: (round(b[1]), b[0]))
    split = _column_split(blocks, page_width)
    if split is None:
        return by_position
    left = [b for b in by_position if b[2] <= split + _COLUMN_GAP]
    right = [b for b in by_position if b[0] >= split - _COLUMN_GAP and b not in left]
    spanning = [b for b in by_position if b not in left and b not in right]
    columns_top = min(b[1] for b in left + right)
    header = [b for b in spanning if b[1] < columns_top]
    footer = [b for b in spanning if b[1] >= columns_top]
    return header + left + right + footer


def _column_split(blocks, page_width: float):
    """The x position of a vertical gap that splits the page into two columns, or None for one column.

    A split is accepted when at most one block in ten (at least one) crosses it, such as a full-width
    header, and each side holds at least three blocks. Among accepted splits the one crossing the fewest blocks wins.
    """
    if len(blocks) < 2 * _MIN_BLOCKS_PER_COLUMN:
        return None
    best = None
    x = page_width * 0.2
    while x <= page_width * 0.8:
        crossing = sum(1 for b in blocks if b[0] < x - _COLUMN_GAP and b[2] > x + _COLUMN_GAP)
        left = sum(1 for b in blocks if b[2] <= x + _COLUMN_GAP)
        right = sum(1 for b in blocks if b[0] >= x - _COLUMN_GAP)
        if (
            crossing <= max(1, len(blocks) // 10)
            and left >= _MIN_BLOCKS_PER_COLUMN
            and right >= _MIN_BLOCKS_PER_COLUMN
            and (best is None or crossing < best[0])
        ):
            best = (crossing, x)
        x += 5
    return None if best is None else best[1]


# ---------------------------------------------------------------- DOCX

_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
_P = f"{{{_W}}}p"
_T = f"{{{_W}}}t"
_TAB = f"{{{_W}}}tab"
_BREAKS = (f"{{{_W}}}br", f"{{{_W}}}cr")
_FALLBACK = f"{{{_MC}}}Fallback"


def _docx_text(content: bytes) -> str:
    import docx

    try:
        document = docx.Document(io.BytesIO(content))
    except Exception as ex:  # noqa: BLE001 - python-docx raises several error types for broken files
        raise PermanentError("UNREADABLE_FILE", f"cannot open DOCX ({ex.__class__.__name__})") from ex

    parts: List[str] = []
    seen_parts = set()
    # Many templates put the name and contact details in the page header.
    for section in document.sections:
        for header in (section.first_page_header, section.header):
            if header.is_linked_to_previous or id(header.part) in seen_parts:
                continue
            seen_parts.add(id(header.part))
            parts.append(_xml_text(header._element))
    parts.append(_xml_text(document.element.body))
    return "\n".join(part for part in parts if part)


def _xml_text(root) -> str:
    """Text of every paragraph under ``root`` in document order: body text, table cells and text boxes.

    Each piece of text belongs to its nearest enclosing paragraph, so a text box anchored inside a paragraph
    becomes its own line instead of being glued to that paragraph. Text boxes are stored twice in many files
    (a modern version and an ``mc:Fallback`` copy for old Word); the fallback copy is skipped.
    """
    paragraphs: Dict[object, List[str]] = {}
    for element in root.iter(_T, _TAB, *_BREAKS):
        paragraph = _owning_paragraph(element)
        if paragraph is None:
            continue
        if element.tag == _T:
            piece = element.text or ""
        elif element.tag == _TAB:
            piece = "\t"
        else:
            piece = "\n"
        paragraphs.setdefault(paragraph, []).append(piece)
    return "\n".join("".join(pieces) for pieces in paragraphs.values())


def _owning_paragraph(element):
    paragraph = None
    for ancestor in _ancestors(element):
        if ancestor.tag == _FALLBACK:
            return None
        if paragraph is None and ancestor.tag == _P:
            paragraph = ancestor
    return paragraph


def _ancestors(element) -> Iterable:
    parent = element.getparent()
    while parent is not None:
        yield parent
        parent = parent.getparent()
