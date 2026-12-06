"""Runs extraction on resume files on this machine and writes the result as JSON.

Nothing is written to the database; the skill dictionary is read from MySQL. The LLM (Ollama) is used unless
``--no-llm`` is given. Examples:

    python scripts\\try_extract.py samples\\cv1.pdf
    python scripts\\try_extract.py samples\\*.pdf samples\\*.docx --output result.json
    python scripts\\try_extract.py samples\\*.pdf --model qwen3:8b --output result-8b.json
    python scripts\\try_extract.py samples\\cv1.docx --no-llm --show-text --output result.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.db import connect  # noqa: E402
from app.errors import PermanentError, TransientError  # noqa: E402
from app.extract.dictionary import SkillDictionary  # noqa: E402
from app.extract.llm import PROMPT_VERSION, LlmExtractor  # noqa: E402
from app.extract.merge import merge  # noqa: E402
from app.extract.text import extract_text  # noqa: E402


def load_dictionary() -> SkillDictionary:
    conn = connect()
    try:
        with conn.cursor() as cur:
            return SkillDictionary.load(cur)
    finally:
        conn.close()


def analyse(
    path: Path,
    dictionary: SkillDictionary,
    extractor: Optional[LlmExtractor],
    max_chars: int,
    show_text: bool,
) -> dict:
    started = time.perf_counter()
    result: dict = {"file": str(path)}
    if not path.is_file():
        result["error"] = "FILE_NOT_FOUND"
        return result
    try:
        extracted = extract_text(path.read_bytes(), max_chars)
    except PermanentError as ex:
        result["error"] = ex.code
        result["detail"] = ex.detail
        return result
    matches = dictionary.find_in_text(extracted.text)

    outcome = None
    if extractor is not None:
        try:
            outcome = extractor.extract(extracted.text)
        except TransientError as ex:
            result["llmError"] = str(ex)
    merged = merge(extracted.text, extracted.truncated, matches, dictionary, outcome)

    result.update(
        {
            "type": extracted.file_type.value,
            "chars": len(extracted.text),
            "truncated": extracted.truncated,
            "seconds": round(time.perf_counter() - started, 2),
        }
    )
    if outcome is not None:
        result["llm"] = {
            "attempts": outcome.attempts,
            "seconds": outcome.seconds,
            "outputTokens": outcome.output_tokens,
            **outcome.timings,
        }
    result["confidence"] = merged.confidence
    result["extractedData"] = merged.data.to_json_dict()
    if show_text:
        result["text"] = extracted.text
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="resume files; wildcards such as samples\\*.pdf are allowed")
    parser.add_argument("--no-llm", action="store_true", help="dictionary only, without calling Ollama")
    parser.add_argument("--model", help="Ollama model to use instead of LLM_MODEL, e.g. qwen3:8b")
    parser.add_argument("--show-text", action="store_true", help="include the extracted text")
    parser.add_argument("--output", help="write the JSON to this file (UTF-8) instead of the console")
    args = parser.parse_args()

    paths = []
    for pattern in args.files:
        if glob.has_magic(pattern):
            matched = sorted(glob.glob(pattern))
            if not matched:
                print(f"No file matches {pattern}, skipped", file=sys.stderr)
            paths.extend(Path(p) for p in matched)
        else:
            paths.append(Path(pattern))
    if not paths:
        print("No resume file to analyse", file=sys.stderr)
        return 1

    settings = get_settings()
    dictionary = load_dictionary()
    print(f"Loaded {len(dictionary)} skill names and aliases", file=sys.stderr)
    extractor = None if args.no_llm else LlmExtractor(settings, model=args.model)
    if extractor is not None:
        print(f"LLM: {extractor.model} ({PROMPT_VERSION}) at {settings.ollama_url}", file=sys.stderr)

    results = []
    for number, path in enumerate(paths, start=1):
        print(f"[{number}/{len(paths)}] {path.name} ...", file=sys.stderr, end=" ", flush=True)
        item = analyse(path, dictionary, extractor, settings.max_text_chars, args.show_text)
        status = item.get("error") or item.get("llmError") or ", ".join(item["extractedData"]["warnings"]) or "ok"
        print(f"{item.get('seconds', 0)} s, {status}", file=sys.stderr)
        results.append(item)

    output = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        # Write the file ourselves: PowerShell's ">" re-encodes program output and breaks Vietnamese text.
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"Wrote {len(results)} result(s) to {args.output}", file=sys.stderr)
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
