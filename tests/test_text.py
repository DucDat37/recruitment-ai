import io
import zipfile

import docx
import pymupdf
import pytest
from docx.oxml import parse_xml

from app.errors import PermanentError
from app.extract.text import ResumeFileType, detect_type, extract_text, tidy

LONG_LINE = "Backend developer with three years of experience building REST APIs in Java."


def make_pdf(*lines: str, encrypted: bool = False) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line)
        y += 18
    options = {}
    if encrypted:
        options = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": "user", "owner_pw": "owner"}
    data = document.tobytes(**options)
    document.close()
    return data


def docx_bytes(document) -> bytes:
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------- type detection


def test_detects_pdf_and_docx_from_content():
    assert detect_type(make_pdf(LONG_LINE)) is ResumeFileType.PDF
    assert detect_type(docx_bytes(docx.Document())) is ResumeFileType.DOCX


def test_rejects_other_content():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("readme.txt", "not a word file")
    assert detect_type(buffer.getvalue()) is None
    assert detect_type(b"PK broken zip") is None
    assert detect_type(b"hello") is None
    with pytest.raises(PermanentError) as error:
        extract_text(b"hello", 1000)
    assert error.value.code == "UNSUPPORTED_FILE"


# ---------------------------------------------------------------- PDF


def test_extracts_pdf_text_with_line_breaks():
    result = extract_text(make_pdf("Skills", "Java, Spring Boot, MySQL", LONG_LINE), 10_000)
    assert result.file_type is ResumeFileType.PDF
    assert result.text.splitlines()[:2] == ["Skills", "Java, Spring Boot, MySQL"]
    assert not result.truncated


def test_pdf_without_text_is_permanent_error():
    with pytest.raises(PermanentError) as error:
        extract_text(make_pdf(), 1000)
    assert error.value.code == "NO_TEXT"


def test_password_protected_pdf_is_permanent_error():
    with pytest.raises(PermanentError) as error:
        extract_text(make_pdf(LONG_LINE, encrypted=True), 1000)
    assert error.value.code == "ENCRYPTED_PDF"


def test_broken_pdf_is_permanent_error():
    with pytest.raises(PermanentError) as error:
        extract_text(b"%PDF-1.7 this is not really a pdf", 1000)
    assert error.value.code in ("UNREADABLE_FILE", "NO_TEXT")


def test_long_text_is_truncated():
    result = extract_text(make_pdf(*([LONG_LINE] * 10)), 200)
    assert result.truncated
    assert len(result.text) == 200


# ---------------------------------------------------------------- DOCX


def test_extracts_docx_paragraphs_tables_and_header_in_order():
    document = docx.Document()
    document.sections[0].header.paragraphs[0].text = "Nguyễn Văn A - a@example.com"
    document.add_paragraph("Kỹ năng")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Ngôn ngữ"
    table.cell(0, 1).text = "Java, Python"
    document.add_paragraph(LONG_LINE)

    lines = extract_text(docx_bytes(document), 10_000).text.splitlines()

    assert lines == ["Nguyễn Văn A - a@example.com", "Kỹ năng", "Ngôn ngữ", "Java, Python", LONG_LINE]


def test_merged_table_cells_are_read_once():
    document = docx.Document()
    table = document.add_table(rows=1, cols=3)
    merged = table.cell(0, 0).merge(table.cell(0, 2))
    merged.text = "Spring Boot"
    document.add_paragraph(LONG_LINE)

    text = extract_text(docx_bytes(document), 10_000).text

    assert text.count("Spring Boot") == 1


def test_text_box_is_its_own_line_and_fallback_copy_is_skipped():
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    mc = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    v = "urn:schemas-microsoft-com:vml"
    wps = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
    run = parse_xml(
        f'<w:r xmlns:w="{w}" xmlns:mc="{mc}" xmlns:v="{v}" xmlns:wps="{wps}">'
        "<mc:AlternateContent>"
        "<mc:Choice Requires=\"wps\"><wps:txbx><w:txbxContent>"
        "<w:p><w:r><w:t>Docker, Kubernetes</w:t></w:r></w:p>"
        "</w:txbxContent></wps:txbx></mc:Choice>"
        "<mc:Fallback><w:pict><v:shape><v:textbox><w:txbxContent>"
        "<w:p><w:r><w:t>Docker, Kubernetes</w:t></w:r></w:p>"
        "</w:txbxContent></v:textbox></v:shape></w:pict></mc:Fallback>"
        "</mc:AlternateContent></w:r>"
    )
    document = docx.Document()
    paragraph = document.add_paragraph("Tools:")
    paragraph._p.append(run)
    document.add_paragraph(LONG_LINE)

    lines = extract_text(docx_bytes(document), 10_000).text.splitlines()

    assert lines == ["Tools:", "Docker, Kubernetes", LONG_LINE]


def test_tabs_and_line_breaks_inside_a_paragraph():
    document = docx.Document()
    paragraph = document.add_paragraph("2023\tCông ty ABC")
    paragraph.add_run().add_break()
    paragraph.add_run("Backend Intern")
    document.add_paragraph(LONG_LINE)

    lines = extract_text(docx_bytes(document), 10_000).text.splitlines()

    assert lines[:2] == ["2023 Công ty ABC", "Backend Intern"]


def test_broken_docx_is_permanent_error():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", "<not-xml")
    with pytest.raises(PermanentError) as error:
        extract_text(buffer.getvalue(), 1000)
    assert error.value.code == "UNREADABLE_FILE"


# ---------------------------------------------------------------- tidy


def test_tidy_keeps_lines_and_squeezes_blank_runs():
    raw = "  Name \r\n\r\n\r\n\r\nSkills:  Java\t\tSQL \x00\n"
    assert tidy(raw) == "Name\n\nSkills: Java SQL"


# ---------------------------------------------------------------- PDF reading order


def make_pdf_with_blocks(blocks, width=595, height=842) -> bytes:
    """``blocks`` are (x, y, text) written in the given order, which becomes the content-stream order."""
    document = pymupdf.open()
    page = document.new_page(width=width, height=height)
    for x, y, text in blocks:
        page.insert_text((x, y), text)
    data = document.tobytes()
    document.close()
    return data


def test_single_column_pdf_is_read_top_to_bottom_whatever_the_stream_order():
    pdf = make_pdf_with_blocks(
        [
            (40, 500, "PROJECTS " + "x" * 60),
            (40, 100, "NGUYEN VAN A " + "y" * 60),
            (40, 300, "TECHNICAL SKILLS " + "z" * 60),
            (40, 200, "EDUCATION " + "w" * 60),
        ]
    )
    lines = extract_text(pdf, 10_000).text.splitlines()
    assert [line.split()[0] for line in lines] == ["NGUYEN", "EDUCATION", "TECHNICAL", "PROJECTS"]


def test_two_column_pdf_is_read_column_by_column():
    sidebar = [(30, 150 + 40 * i, f"Sidebar {i}") for i in range(4)]
    main = [(230, 150 + 40 * i, f"Main column line {i} " + "m" * 40) for i in range(4)]
    header = [(30, 60, "NGUYEN VAN A - Backend Developer - a@example.com - 0901234567 - Ha Noi, Viet Nam")]
    pdf = make_pdf_with_blocks(main + header + sidebar)

    lines = extract_text(pdf, 10_000).text.splitlines()

    assert lines[0].startswith("NGUYEN VAN A")
    assert [line.split()[0] for line in lines[1:]] == ["Sidebar"] * 4 + ["Main"] * 4
