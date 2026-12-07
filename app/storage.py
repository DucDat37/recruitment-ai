"""Downloads resume files from Cloudinary, where recruitment-be stores them.

Files are ``raw`` assets with the ``authenticated`` delivery type, so they are fetched through a signed
download link, the same kind recruitment-be creates with ``privateDownload``. ``storage_key`` is the
Cloudinary public id.
"""

from __future__ import annotations

import time
from typing import Optional
from urllib.parse import unquote, urlparse

import requests

from app.config import Settings, get_settings
from app.errors import PermanentError, TransientError

RESOURCE_TYPE = "raw"
DELIVERY_TYPE = "authenticated"
LINK_SECONDS = 300
TIMEOUT_SECONDS = 30
MAX_FILE_BYTES = 10 * 1024 * 1024
"""recruitment-be accepts 5 MB; anything far larger is not a resume this worker should read."""


class StorageNotConfiguredError(Exception):
    """``CLOUDINARY_URL`` is missing; the worker cannot start."""


class ResumeStorage:
    def __init__(self, settings: Optional[Settings] = None, session: Optional[requests.Session] = None) -> None:
        s = settings or get_settings()
        raw_url = s.cloudinary_url.get_secret_value().strip() if s.cloudinary_url is not None else ""
        if not raw_url:
            raise StorageNotConfiguredError("CLOUDINARY_URL is not set")
        # cloudinary://<api key>:<api secret>@<cloud name>, the same value recruitment-be uses
        parsed = urlparse(raw_url)
        if parsed.scheme != "cloudinary" or not (parsed.username and parsed.password and parsed.hostname):
            raise StorageNotConfiguredError("CLOUDINARY_URL must look like cloudinary://<key>:<secret>@<cloud>")
        self._credentials = {
            "cloud_name": parsed.hostname,
            "api_key": unquote(parsed.username),
            "api_secret": unquote(parsed.password),
        }
        self._session = session or requests.Session()

    def download_url(self, storage_key: str) -> str:
        """A signed link that stops working after ``LINK_SECONDS``."""
        from cloudinary.utils import private_download_url

        return private_download_url(
            storage_key,
            "",
            resource_type=RESOURCE_TYPE,
            type=DELIVERY_TYPE,
            expires_at=int(time.time()) + LINK_SECONDS,
            **self._credentials,
        )

    def download(self, storage_key: str) -> bytes:
        """The file content. A missing file is permanent; network and server errors are transient."""
        url = self.download_url(storage_key)
        try:
            response = self._session.get(url, timeout=TIMEOUT_SECONDS, stream=True)
        except requests.RequestException as ex:
            raise TransientError("STORAGE_UNAVAILABLE", ex.__class__.__name__) from ex
        with response:
            if response.status_code in (404, 410):
                raise PermanentError("FILE_NOT_FOUND", f"Cloudinary answered {response.status_code}")
            if response.status_code != 200:
                raise TransientError("STORAGE_UNAVAILABLE", f"Cloudinary answered {response.status_code}")
            content = bytearray()
            try:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    content.extend(chunk)
                    if len(content) > MAX_FILE_BYTES:
                        raise PermanentError("FILE_TOO_LARGE", f"more than {MAX_FILE_BYTES} bytes")
            except requests.RequestException as ex:
                raise TransientError("STORAGE_UNAVAILABLE", ex.__class__.__name__) from ex
        return bytes(content)
