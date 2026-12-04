import pytest

from app.normalize import normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # Same cases as SkillNormalizerTest in recruitment-be
        ("Giao tiếp", "giao tiep"),
        ("Tư duy phản biện", "tu duy phan bien"),
        ("Đà Nẵng", "da nang"),
        ("  Java    Script ", "java script"),
        ("C++", "c++"),
        ("C#", "c#"),
        ("C", "c"),
        ("Node.js", "node.js"),
        (".NET", ".net"),
    ],
)
def test_matches_java_skill_normalizer(raw, expected):
    assert normalize(raw) == expected


def test_collapses_newlines_tabs_and_non_breaking_spaces():
    assert normalize("Spring Boot\n\tMySQL") == "spring boot mysql"


def test_handles_precomposed_and_decomposed_vietnamese_alike():
    precomposed = "Kỹ năng"
    decomposed = "Kỹ năng"
    assert normalize(precomposed) == normalize(decomposed) == "ky nang"


def test_empty_text():
    assert normalize("   ") == ""
