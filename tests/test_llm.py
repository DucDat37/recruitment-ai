import json

import httpx
import ollama
import pytest

from app.config import Settings
from app.errors import TransientError
from app.extract.llm import WARNING_INVALID_OUTPUT, LlmExtractor
from app.extract.schemas import LlmResumeResult, llm_json_schema

VALID = {
    "language": "vi",
    "contact": {"fullName": "Nguyễn Văn A", "email": None, "phone": None, "location": "Hà Nội"},
    "headline": "Java Backend Developer",
    "education": [],
    "experience": [
        {
            "company": "ABC",
            "title": "Intern",
            "startDate": "2024-06",
            "endDate": None,
            "isCurrent": True,
        }
    ],
    "projects": [],
    "certifications": [],
    "awards": [{"name": "Giải Nhì Olympic Tin học", "issuer": None, "year": 2024}],
    "languages": [],
    "skills": ["Java", "Spring Boot"],
}


def settings(**overrides):
    values = {"db_password": "x", "llm_model": "qwen3:4b", "llm_num_ctx": 8192, "llm_timeout_seconds": 60}
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeClient:
    """Answers chat() with the given contents in turn, or raises the given exceptions."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return {
            "message": {"role": "assistant", "content": answer},
            "eval_count": 100,
            "prompt_eval_count": 1500,
            "load_duration": 2_000_000_000,
            "prompt_eval_duration": 30_500_000_000,
            "eval_duration": 60_000_000_000,
        }


def test_valid_answer_on_first_try():
    client = FakeClient(json.dumps(VALID, ensure_ascii=False))
    outcome = LlmExtractor(settings(), client=client).extract("CV text")

    assert outcome.attempts == 1
    assert outcome.warning is None
    assert outcome.output_tokens == 100
    assert outcome.result.contact.full_name == "Nguyễn Văn A"
    assert outcome.result.experience[0].is_current is True
    assert outcome.result.awards[0].year == 2024
    assert outcome.result.skills == ["Java", "Spring Boot"]


def test_request_uses_schema_temperature_zero_and_no_thinking():
    client = FakeClient(json.dumps(VALID))
    LlmExtractor(settings(llm_num_ctx=4096), client=client, model="qwen3:8b").extract("CV text")

    call = client.calls[0]
    assert call["model"] == "qwen3:8b"
    assert call["think"] is False
    assert call["options"] == {"temperature": 0, "num_ctx": 4096}
    assert call["format"] == llm_json_schema()
    assert call["messages"][0]["role"] == "system"
    assert "CV text" in call["messages"][1]["content"]


def test_invalid_answer_is_retried_with_the_error():
    client = FakeClient('{"skills": "Java"}', json.dumps(VALID))
    outcome = LlmExtractor(settings(), client=client).extract("CV text")

    assert outcome.attempts == 2
    assert outcome.result is not None
    assert outcome.output_tokens == 200
    assert outcome.timings == {"load": 4.0, "prompt": 61.0, "generate": 120.0, "promptTokens": 3000}
    retry_messages = client.calls[1]["messages"]
    assert retry_messages[2] == {"role": "assistant", "content": '{"skills": "Java"}'}
    assert "skills" in retry_messages[3]["content"]


def test_two_invalid_answers_give_a_warning_and_no_result():
    client = FakeClient("not json", "")
    outcome = LlmExtractor(settings(), client=client).extract("CV text")

    assert outcome.result is None
    assert outcome.attempts == 2
    assert outcome.warning == WARNING_INVALID_OUTPUT


@pytest.mark.parametrize(
    "error, code",
    [
        (ConnectionError("Failed to connect to Ollama"), "LLM_UNAVAILABLE"),
        (httpx.ConnectError("refused"), "LLM_UNAVAILABLE"),
        (httpx.ReadTimeout("timed out"), "LLM_UNAVAILABLE"),
        (ollama.ResponseError("server error", 500), "LLM_UNAVAILABLE"),
        (ollama.ResponseError("model 'qwen3:4b' not found", 404), "LLM_MODEL_NOT_FOUND"),
    ],
)
def test_ollama_failures_are_transient(error, code):
    extractor = LlmExtractor(settings(), client=FakeClient(error))
    with pytest.raises(TransientError) as raised:
        extractor.extract("CV text")
    assert raised.value.code == code
    assert "CV text" not in str(raised.value)


def test_schema_requires_every_key_and_uses_camel_case():
    schema = llm_json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert "awards" in schema["properties"]
    experience = schema["$defs"]["Experience"]
    assert {"startDate", "endDate", "isCurrent"} <= set(experience["required"])


def test_schema_has_no_free_text_descriptions():
    schema = llm_json_schema()
    assert "summary" not in schema["properties"]
    assert "description" not in schema["$defs"]["Experience"]["properties"]
    assert "description" not in schema["$defs"]["Project"]["properties"]


def test_missing_keys_still_validate():
    result = LlmResumeResult.model_validate_json('{"skills": ["Java"]}')
    assert result.awards == []
    assert result.contact.email is None


def test_null_text_and_misplaced_descriptions_become_null():
    long_text = "Chịu trách nhiệm phân tích đối tượng mục tiêu, phác thảo thông điệp truyền thông chính và triển khai."
    result = LlmResumeResult.model_validate(
        {
            "contact": {"email": "null", "location": " N/A "},
            "experience": [{"company": "null", "title": "Thực tập sinh Marketing"}],
            "projects": [{"name": "Đồ án môn học", "role": long_text}],
        }
    )
    assert result.contact.email is None
    assert result.contact.location is None
    assert result.experience[0].company is None
    assert result.experience[0].title == "Thực tập sinh Marketing"
    assert result.projects[0].role is None
