"""Fail-fast standalone replay check; this is not an OS security sandbox."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deny-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    blocked = args.deny_root.resolve()
    attempts = []

    def audit(event: str, values: tuple) -> None:
        if event == "import" and values and str(values[0]).split(".")[0] == "math_tutor":
            attempts.append("legacy import")
            raise RuntimeError("Legacy package import attempted")
        if event not in {"open", "sqlite3.connect"} or not values or isinstance(values[0], int):
            return
        try:
            value = os.fsdecode(values[0])
        except TypeError:
            return
        if value.startswith("file:"):
            value = unquote(urlparse(value).path)
            if len(value) > 3 and value[0] == "/" and value[2] == ":":
                value = value[1:]
        if value == ":memory:":
            return
        try:
            path = Path(value).resolve()
        except (OSError, ValueError):
            return
        if path.is_relative_to(blocked):
            attempts.append(str(path))
            raise PermissionError("Legacy project file access attempted")

    sys.addaudithook(audit)
    from structured_math_retrieval.artifacts import json_write, source_fingerprint
    from structured_math_retrieval.benchmark import run_replay
    from structured_math_retrieval.config import load_settings

    summary = asyncio.run(run_replay(load_settings(), args.output.resolve(), ablations=args.ablate))
    result = {
        "legacy_file_or_import_attempts": len(attempts),
        "math_tutor_available": importlib.util.find_spec("math_tutor") is not None,
        "streamlit_available": importlib.util.find_spec("streamlit") is not None,
        "langgraph_available": importlib.util.find_spec("langgraph") is not None,
        "source_code_sha256": source_fingerprint(),
        "matched_cases": summary["matched_cases"],
        "remote_api_calls": summary["remote_api_calls"],
        "scope": "Python audit events and import availability in this run; not an OS security sandbox.",
    }
    if attempts or result["math_tutor_available"] or result["streamlit_available"] or result["langgraph_available"]:
        raise RuntimeError("Standalone environment boundary check failed")
    json_write(args.output / "standalone-check.json", result)
    print(json.dumps({"summary": summary, "standalone": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
