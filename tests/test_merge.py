from datetime import date

import pytest

from app.extract.dictionary import SkillDictionary
from app.extract.llm import WARNING_INVALID_OUTPUT, LlmOutcome
from app.extract.merge import (
    find_email,
    find_phone,
    normalize_llm_phone,
    merge,
    parse_month,
    tidy_experience,
    total_experience_months,
)
from app.extract.schemas import Contact, Experience, LlmResumeResult

TODAY = date(2026, 12, 6)

SKILLS = [
    (1, "Java", "java"),
    (2, "Spring Boot", "spring boot"),
    (3, "MySQL", "mysql"),
    (4, "Go", "go"),
    (5, "Giao tiếp", "giao tiep"),
    (6, "Git", "git"),
    (7, "GitHub", "github"),
    (8, "Python", "python"),
]
ALIASES = [(4, "golang")]

TEXT = """Nguyễn Văn A
Email: nguyen.a@example.com | SĐT: 0912 345 678
Kỹ năng
Java, Spring Boot, Golang
Kinh nghiệm
Công ty ABC: làm việc với MySQL, Figma và giao tiếp với khách hàng.
""" + "Mô tả thêm. " * 30


@pytest.fixture
def dictionary():
    return SkillDictionary.from_rows(SKILLS, ALIASES)


def outcome(attempts=1, **fields):
    return LlmOutcome(LlmResumeResult(**fields), attempts, None, 1.0, 10)


def by_id(data):
    return {skill.skill_id: skill for skill in data.skills}


def test_skill_sources_and_confidence(dictionary):
    matches = dictionary.find_in_text(TEXT)
    llm = outcome(skills=["Java", "Golang", "Giao tiếp", "Figma", "figma", "Python"])

    data = merge(TEXT, False, matches, dictionary, llm, TODAY).data
    skills = by_id(data)

    assert (skills[1].source, skills[1].confidence, skills[1].matched_text) == ("BOTH", 0.95, "Java")
    assert (skills[4].source, skills[4].matched_text) == ("BOTH", "Golang")
    assert (skills[2].source, skills[2].confidence) == ("DICTIONARY", 0.75)  # in the skills section
    assert (skills[3].source, skills[3].confidence) == ("DICTIONARY", 0.6)  # in the experience section
    assert (skills[5].source, skills[5].confidence) == ("BOTH", 0.95)
    assert skills[2].name == "Spring Boot"
    # Figma is not in the dictionary (kept once); Python is not in the resume at all (dropped)
    assert data.unmatched_skills == ["Figma"]


def test_llm_only_skill_and_sentences_dropped(dictionary):
    text = "Kinh nghiệm\nViết dịch vụ bằng go cho hệ thống thanh toán.\n" + "x " * 200
    matches = dictionary.find_in_text(text)  # "go" is ambiguous outside the skills section
    llm = outcome(skills=["Go", "Viết dịch vụ bằng go cho hệ thống thanh toán"])

    data = merge(text, False, matches, dictionary, llm, TODAY).data

    assert [(s.skill_id, s.source, s.confidence) for s in data.skills] == [(4, "LLM", 0.8)]
    assert data.unmatched_skills == []


def test_llm_fields_are_copied_and_contact_regex_wins(dictionary):
    llm = outcome(
        language="vi",
        contact=Contact(full_name="Nguyễn Văn A", email="wrong@example", phone="912345678"),
        headline="Backend Developer",
        awards=[{"name": "Giải Nhì Olympic Tin học", "year": 2024}],
        experience=[{"company": "ABC", "start_date": "06/2024", "end_date": "Hiện tại"}],
    )

    merged = merge(TEXT, False, [], dictionary, llm, TODAY)
    data = merged.data

    assert data.contact.full_name == "Nguyễn Văn A"
    assert data.contact.email == "nguyen.a@example.com"
    assert data.contact.phone == "0912345678"
    assert data.headline == "Backend Developer"
    assert data.awards[0].name == "Giải Nhì Olympic Tin học"
    assert data.experience[0].start_date == "2024-06"
    assert data.experience[0].end_date is None
    assert data.experience[0].is_current is True
    assert data.total_experience_months == 31  # June 2024 to December 2026
    assert data.warnings == []
    assert merged.confidence == 0.9


def test_json_uses_contract_keys(dictionary):
    data = merge(TEXT, False, dictionary.find_in_text(TEXT), dictionary, outcome(skills=["Java"]), TODAY).data
    json_dict = data.to_json_dict()

    assert json_dict["schemaVersion"] == 1
    assert {"totalExperienceMonths", "unmatchedSkills", "awards", "certifications"} <= set(json_dict)
    assert set(json_dict["contact"]) == {"fullName", "email", "phone", "location"}
    assert set(json_dict["skills"][0]) == {"skillId", "name", "matchedText", "confidence", "source"}


def test_without_llm_uses_dictionary_and_regex_only(dictionary):
    merged = merge(TEXT, True, dictionary.find_in_text(TEXT), dictionary, None, TODAY)

    assert merged.data.warnings == ["TRUNCATED", "LLM_UNAVAILABLE"]
    assert merged.data.contact.email == "nguyen.a@example.com"
    assert merged.data.total_experience_months is None
    assert {s.source for s in merged.data.skills} == {"DICTIONARY"}
    assert merged.confidence == 0.45


def test_invalid_llm_output_and_low_text(dictionary):
    llm = LlmOutcome(None, 2, WARNING_INVALID_OUTPUT, 3.0, None)
    merged = merge("Java developer " * 10, False, [], dictionary, llm, TODAY)

    assert merged.data.warnings == ["LOW_TEXT", "LLM_INVALID_OUTPUT"]
    assert merged.confidence == 0.5


def test_retried_llm_lowers_confidence(dictionary):
    assert merge(TEXT, False, [], dictionary, outcome(attempts=2), TODAY).confidence == 0.8


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2024-06", (2024, 6)),
        ("2024/6", (2024, 6)),
        ("06/2024", (2024, 6)),
        ("6.2024", (2024, 6)),
        ("2024", (2024, 1)),
        ("2024-13", None),
        ("Present", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_month(value, expected):
    assert parse_month(value) == expected


def test_tidy_experience_end_date_wins_over_current_flag():
    item = tidy_experience(Experience(start_date="2023", end_date="05/2024", is_current=True))
    assert (item.start_date, item.end_date, item.is_current) == ("2023-01", "2024-05", False)


def test_total_months_counts_overlaps_once():
    jobs = [
        Experience(start_date="2022-01", end_date="2022-06"),  # 6 months
        Experience(start_date="2022-04", end_date="2022-09"),  # overlaps, adds 3
        Experience(start_date="2023-01", end_date="2023-01"),  # 1 month
        Experience(start_date="2026-11", is_current=True),  # 2 months up to December 2026
        Experience(start_date="2021-01"),  # no end, not current: ignored
        Experience(start_date="sometime", end_date="2020-01"),  # unreadable start: ignored
    ]
    assert total_experience_months(jobs, TODAY) == 12


def test_total_months_edge_cases():
    assert total_experience_months([], TODAY) == 0
    assert total_experience_months([Experience(company="ABC")], TODAY) is None
    assert total_experience_months([Experience(start_date="2026-10", end_date="2027-06")], TODAY) == 3


@pytest.mark.parametrize(
    "text, expected",
    [
        ("SĐT: 0912 345 678", "0912345678"),
        ("Phone: +84 912.345.678", "0912345678"),
        ("(+84) 912-345-678", "0912345678"),
        ("Tel 024 3869 1234", "02438691234"),
        ("2019 - 2023, GPA 3.2", None),
        ("ID 10912345678", None),
    ],
)
def test_find_phone(text, expected):
    assert find_phone(text) == expected


def test_find_email():
    assert find_email("Liên hệ: tran.dat-37@mail.example.edu.vn.") == "tran.dat-37@mail.example.edu.vn"
    assert find_email("no email here @ all") is None


def test_compound_skills_are_split_when_a_part_is_known(dictionary):
    text = "Skills\nJava (Spring Boot), Python (FastAPI), Git/GitHub, UI/UX Design\n" + "x " * 200
    llm = outcome(skills=["Java (Spring Boot)", "Python (FastAPI)", "Git/GitHub", "UI/UX Design"])

    data = merge(text, False, [], dictionary, llm, TODAY).data

    assert [(s.name, s.matched_text, s.source) for s in data.skills] == [
        ("Java", "Java", "LLM"),
        ("Spring Boot", "Spring Boot", "LLM"),
        ("Python", "Python", "LLM"),
        ("Git", "Git", "LLM"),
        ("GitHub", "GitHub", "LLM"),
    ]
    assert data.unmatched_skills == ["FastAPI", "UI/UX Design"]


@pytest.mark.parametrize(
    "llm_email, expected",
    [("me@example.com", "me@example.com"), ("reallygreatsite.com", None), ("@handle", None)],
)
def test_llm_email_kept_only_when_valid(dictionary, llm_email, expected):
    text = "Nguyễn Văn A\nreallygreatsite.com\n@handle\n" + "x " * 200
    llm = outcome(contact=Contact(email=llm_email, phone="+1 234 567 890"))

    data = merge(text, False, [], dictionary, llm, TODAY).data

    assert data.contact.email == expected
    assert data.contact.phone == "+1234567890"


@pytest.mark.parametrize(
    "llm_phone, expected",
    [
        ("123-456-7890", "1234567890"),
        ("+1 (234) 567-890", "+1234567890"),
        ("+84 912 345 678", "0912345678"),
        ("(+84) 912-345-678", "0912345678"),
        ("0912.345.678", "0912345678"),
        ("12345", None),
        ("+1234567890123456", None),
    ],
)
def test_normalize_llm_phone(llm_phone, expected):
    assert normalize_llm_phone(llm_phone) == expected


def test_llm_phone_is_stored_as_digits_when_the_text_has_no_vietnamese_number(dictionary):
    llm = outcome(contact=Contact(phone="123-456-7890"))
    assert merge("x " * 200, False, [], dictionary, llm, TODAY).data.contact.phone == "1234567890"


def test_llm_phone_without_enough_digits_is_dropped(dictionary):
    llm = outcome(contact=Contact(phone="Phone"))
    assert merge("x " * 200, False, [], dictionary, llm, TODAY).data.contact.phone is None
