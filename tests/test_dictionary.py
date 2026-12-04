import pytest

from app.extract.dictionary import SkillDictionary

SKILLS = [
    (1, "Java", "java"),
    (2, "JavaScript", "javascript"),
    (3, "C", "c"),
    (4, "C++", "c++"),
    (5, "C#", "c#"),
    (6, "Go", "go"),
    (7, "Node.js", "node.js"),
    (8, ".NET", ".net"),
    (9, "Spring Boot", "spring boot"),
    (10, "Spring Framework", "spring"),
    (11, "React", "react"),
    (12, "Giao tiếp", "giao tiep"),
    (13, "MySQL", "mysql"),
]
ALIASES = [
    (2, "js"),
    (4, "cpp"),
    (6, "golang"),
    (7, "nodejs"),
    (7, "node"),
    (11, "reactjs"),
    (11, "react.js"),
    (8, "dotnet"),
]


@pytest.fixture
def dictionary():
    return SkillDictionary.from_rows(SKILLS, ALIASES)


def ids(matches):
    return [m.skill_id for m in matches]


def test_lookup_uses_normalized_names_and_aliases(dictionary):
    assert dictionary.lookup("  ReactJS ").skill_id == 11
    assert dictionary.lookup("Giao Tiếp").skill_id == 12
    assert dictionary.lookup("Golang").name == "Go"
    assert dictionary.lookup("Kotlin") is None


def test_skill_name_wins_over_alias_with_same_key():
    dictionary = SkillDictionary.from_rows([(1, "Go", "go"), (2, "Golang Tools", "golang tools")], [(2, "go")])
    assert dictionary.lookup("go").skill_id == 1


def test_alias_of_unknown_skill_is_ignored():
    dictionary = SkillDictionary.from_rows([(1, "Java", "java")], [(99, "jdk")])
    assert dictionary.lookup("jdk") is None
    assert len(dictionary) == 1


def test_token_boundaries_keep_symbols(dictionary):
    text = "Kỹ năng\nJava, JavaScript, C++, C#, C và .NET"
    assert sorted(ids(dictionary.find_in_text(text))) == [1, 2, 3, 4, 5, 8]


def test_java_does_not_match_inside_javascript(dictionary):
    assert ids(dictionary.find_in_text("Built a dashboard in JavaScript.")) == [2]


def test_short_alias_does_not_match_inside_dotted_name(dictionary):
    matches = dictionary.find_in_text("Skills\nNode.js, MySQL.")
    assert ids(matches) == [7, 13]
    assert matches[0].matched_text == "node.js"


def test_dot_ending_a_sentence_is_not_part_of_the_name(dictionary):
    assert ids(dictionary.find_in_text("Worked mostly with MySQL. Also Spring Boot.")) == [13, 9]


def test_longer_key_hides_shorter_key_in_the_same_place(dictionary):
    matches = dictionary.find_in_text("Experience\nDeveloped services with Spring Boot")
    assert ids(matches) == [9]


def test_ambiguous_keys_only_count_in_skills_section(dictionary):
    text = (
        "Kinh nghiệm làm việc\n"
        "Wrote a C tool. Learned to react quickly; I go to meetups and use Node at home.\n"
        "Golang microservices in production.\n"
        "Kỹ năng\n"
        "C, Go, React, Node\n"
    )
    matches = {m.skill_id: m for m in dictionary.find_in_text(text)}
    # Golang is not ambiguous, so it counts outside the skills section too.
    assert matches[6].occurrences == 2 and matches[6].in_skills_section
    assert matches[3].occurrences == 1 and matches[3].in_skills_section
    assert matches[11].occurrences == 1
    assert matches[7].occurrences == 1


def test_ambiguous_keys_are_ignored_without_skills_section(dictionary):
    assert dictionary.find_in_text("I react fast and go far with C.") == []


def test_skills_section_ends_at_next_heading(dictionary):
    text = "Skills\nGo\nProjects\nGo kart racing game\n"
    [match] = dictionary.find_in_text(text)
    assert match.skill_id == 6 and match.occurrences == 1


def test_programming_languages_heading_is_a_skills_heading_but_languages_is_not(dictionary):
    text = "Education\nProgramming languages: C, Java\nLanguages\nC level French\n"
    matches = {m.skill_id: m for m in dictionary.find_in_text(text)}
    assert matches[3].occurrences == 1
    assert matches[1].in_skills_section


def test_heading_with_content_on_same_line(dictionary):
    matches = dictionary.find_in_text("Skills: Go, C#")
    assert ids(matches) == [6, 5]
    assert all(m.in_skills_section for m in matches)


def test_vietnamese_soft_skill_with_diacritics(dictionary):
    matches = dictionary.find_in_text("Kỹ năng mềm\n- Giao tiếp tốt, làm việc nhóm")
    assert ids(matches) == [12]


def test_counts_occurrences_and_keeps_first_appearance_order(dictionary):
    text = "Experience\nMySQL tuning. Java services. More Java.\n"
    matches = dictionary.find_in_text(text)
    assert ids(matches) == [13, 1]
    assert matches[1].occurrences == 2
    assert not matches[1].in_skills_section


def test_soft_skill_lines_do_not_close_the_skills_section(dictionary):
    text = "Kỹ năng\nLàm việc nhóm\nNatural Language Processing\nGo, C\n"
    assert sorted(ids(dictionary.find_in_text(text))) == [3, 6]


def test_job_title_line_does_not_open_the_skills_section(dictionary):
    text = "Kinh nghiệm làm việc\nBackend Developer\nLập trình viên Java\nI go to the office by bus.\n"
    assert ids(dictionary.find_in_text(text)) == [1]


@pytest.mark.parametrize("heading", ["Work Experience", "Personal projects", "Foreign languages", "1. Học vấn"])
def test_headings_with_a_prefix_close_the_skills_section(dictionary, heading):
    text = f"Skills\nGo\n{heading}\nGo\n"
    [match] = dictionary.find_in_text(text)
    assert match.occurrences == 1


@pytest.mark.parametrize("heading", ["Soft skills", "TECHNICAL SKILLS:", "Công cụ", "Tech stack"])
def test_skill_headings_with_a_prefix_open_the_skills_section(dictionary, heading):
    text = f"Experience\nGo\n{heading}\nGo\n"
    [match] = dictionary.find_in_text(text)
    assert match.occurrences == 1 and match.in_skills_section


@pytest.mark.parametrize("label", ["Tech:", "Tech stack:", "Công nghệ:", "Công cụ :", "Technologies:"])
def test_labelled_skill_list_counts_outside_skills_section(dictionary, label):
    text = f"Projects\nTeam size: 3 · Role: Front-end · {label} React, Node, Go\nI go to work and react calmly.\n"
    matches = {m.skill_id: m for m in dictionary.find_in_text(text)}
    assert set(matches) == {11, 7, 6}
    assert all(m.occurrences == 1 and m.in_skills_section for m in matches.values())
