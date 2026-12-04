"""Errors that decide what happens to an AI job (see the contract in recruitment-be)."""

from __future__ import annotations


class TaskError(Exception):
    """Base class. ``code`` is a short English identifier stored in ``ai_processing_jobs.error_message``."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


class PermanentError(TaskError):
    """Retrying cannot help (unreadable file, scanned PDF without text...): the job fails at once."""


class TransientError(TaskError):
    """May succeed later (network, Cloudinary, Ollama down): the job is retried while attempts remain."""
