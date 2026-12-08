# AGENTS.md - Rules for AI agents and developers in recruitment-ai

`recruitment-ai` is the Python worker that analyses resumes for the `recruitment-be` Spring Boot backend
(graduation project). It extracts information and skills from uploaded resumes with a local LLM (Ollama) and
a skill dictionary, and stores resume and job posting embeddings in Qdrant.

## 1. How it talks to the backend

- There is **no HTTP API**. The two services share the MySQL database `recruitment_db`; the table
  `ai_processing_jobs` is the job queue.
- **recruitment-be owns the schema** (Flyway). Never create, alter or drop tables here.
- The contract (which tables each side writes, job states, the `extracted_data` format, `source_hash`, Qdrant
  naming) is in `recruitment-be/docs/ai-service-contract.md`. If code and contract disagree, fix the
  contract first, then the code, and tell the user.
- Write timestamps with `NOW(6)` in SQL; sessions use `time_zone = '+07:00'` (see `app/db.py`).
- Skill text must be normalized with `app/normalize.py`, which mirrors `SkillNormalizer` in the backend.

## 2. Git

- **Never commit directly to `main`.** One branch per milestone (`feat/*`, `fix/*`, `chore/*`, `docs/*`,
  `refactor/*`) and a Pull Request.
- Conventional Commits in English, e.g. `feat(extract): add skill dictionary matcher`.
- Do not add `Co-Authored-By` or `Claude-Session` trailers.

## 3. Language

- Code, identifiers, comments, docstrings, log messages and `error_message` values: **English**.
- Documents in `docs/` and `README.md`: Vietnamese.

## 4. Privacy

- Never log resume content (text, names, emails, phone numbers). Log ids, task types, outcomes and timings.
- Sample resumes live in `samples/`, which git ignores. Do not commit real people's CVs.

## 5. Python

- Target **Python 3.13** on the user's Windows machine (`py -3.13 -m venv .venv`). Keep the code runnable on
  3.10 as well (the agent sandbox): avoid `tomllib`, `typing.Self`,
  `StrEnum` and exception groups.
- Use `from __future__ import annotations`, type hints, and small modules with one job each.
- Configuration only through `app/config.py` (environment variables or `.env`).
- Dependencies go in `requirements.txt` with a minimum version.

## 6. Tests

- `pytest` from the repository root. Tests that need MySQL are marked `@pytest.mark.db`; run the rest with
  `pytest -m "not db"`.
- Do not call Ollama, Cloudinary or Qdrant from unit tests; mock them.
- Before finishing a task, run the tests that do not need external services.
