from urllib.parse import parse_qs, urlparse

import pytest
import requests

from app.config import Settings
from app.errors import PermanentError, TransientError
from app.storage import MAX_FILE_BYTES, ResumeStorage, StorageNotConfiguredError


def settings(**overrides):
    values = {"db_password": "x", "cloudinary_url": "cloudinary://123456:secret@demo-cloud"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


class FakeResponse:
    def __init__(self, status_code=200, chunks=(b"%PDF-1.7 data",), error=None):
        self.status_code = status_code
        self._chunks = chunks
        self._error = error

    def iter_content(self, chunk_size):
        for chunk in self._chunks:
            yield chunk
        if self._error:
            raise self._error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.urls = []

    def get(self, url, timeout, stream):
        self.urls.append(url)
        if self.error:
            raise self.error
        return self.response


def test_needs_cloudinary_url():
    with pytest.raises(StorageNotConfiguredError):
        ResumeStorage(settings(cloudinary_url=None))


def test_download_url_is_a_signed_raw_authenticated_link():
    url = ResumeStorage(settings(), FakeSession()).download_url("resumes/7/cv.pdf")
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    assert parsed.path == "/v1_1/demo-cloud/raw/download"
    assert query["public_id"] == ["resumes/7/cv.pdf"]
    assert query["type"] == ["authenticated"]
    assert query["api_key"] == ["123456"]
    assert "signature" in query and "expires_at" in query
    assert "secret" not in url


def test_download_returns_the_content():
    session = FakeSession(FakeResponse(chunks=(b"%PDF-", b"1.7")))
    assert ResumeStorage(settings(), session).download("resumes/7/cv.pdf") == b"%PDF-1.7"


@pytest.mark.parametrize("status", [404, 410])
def test_missing_file_is_permanent(status):
    storage = ResumeStorage(settings(), FakeSession(FakeResponse(status_code=status)))
    with pytest.raises(PermanentError) as error:
        storage.download("resumes/7/cv.pdf")
    assert error.value.code == "FILE_NOT_FOUND"


@pytest.mark.parametrize("status", [401, 500, 503])
def test_other_statuses_are_transient(status):
    storage = ResumeStorage(settings(), FakeSession(FakeResponse(status_code=status)))
    with pytest.raises(TransientError) as error:
        storage.download("resumes/7/cv.pdf")
    assert error.value.code == "STORAGE_UNAVAILABLE"


def test_network_errors_are_transient():
    storage = ResumeStorage(settings(), FakeSession(error=requests.ConnectionError("down")))
    with pytest.raises(TransientError):
        storage.download("resumes/7/cv.pdf")


def test_errors_while_reading_are_transient():
    response = FakeResponse(chunks=(b"%PDF-",), error=requests.ConnectionError("reset"))
    with pytest.raises(TransientError):
        ResumeStorage(settings(), FakeSession(response)).download("resumes/7/cv.pdf")


def test_huge_files_are_refused():
    chunk = b"x" * (1024 * 1024)
    response = FakeResponse(chunks=[chunk] * (MAX_FILE_BYTES // len(chunk) + 1))
    with pytest.raises(PermanentError) as error:
        ResumeStorage(settings(), FakeSession(response)).download("resumes/7/cv.pdf")
    assert error.value.code == "FILE_TOO_LARGE"
