from __future__ import annotations

import re
from pathlib import Path
from typing import Dict


def ensure_repo_path(repo: str) -> Path:
    p = Path(repo).resolve()

    # Create the repo directory if it does not exist.
    if not p.exists():
        p.mkdir(parents=True, exist_ok=True)

    if not p.is_dir():
        raise SystemExit(f"Invalid repo path (not a directory): {repo}")

    return p


def strip_code_fences(text: str) -> str:
    """Strip a single pair of surrounding markdown code fences, if present."""
    if not text:
        return ""

    s = text.strip()
    s = re.sub(r"^\s*Here is the code:\s*", "", s, flags=re.IGNORECASE)
    lines = s.splitlines()

    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].lstrip().startswith("```"):
        lines = lines[:-1]

    return "\n".join(lines).strip()


def extract_first_code_block(text: str) -> str:
    """Extract the first fenced code block from text, or return the original text.

    This is used to handle cases where the model returns intro prose followed
    by a ```python fenced block. We want to keep only the fenced block content
    and discard the leading prose before further cleanup.
    """
    if not text:
        return ""

    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            start = i
            break

    # No fenced block found; return the text as-is.
    if start is None:
        return text

    end = None
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("```"):
            end = j
            break

    # If no closing fence is found, return from the first fence onward.
    if end is None:
        return "\n".join(lines[start:])

    return "\n".join(lines[start : end + 1])


def parse_file_bundle(text: str) -> Dict[str, str]:
    """Parse a multi-file bundle in the ===FILE: path=== format.

    Expected format:

    ===FILE: relative/path===
    <file content>
    ===END FILE===

    Returns:
        A mapping of relative file paths to their content. If no valid file
        blocks are found, returns an empty dict.
    """
    if not text:
        return {}

    lines = text.splitlines()
    files: Dict[str, str] = {}
    current_path: str | None = None
    current_content: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")

        if line.strip().startswith("===FILE:") and line.strip().endswith("==="):
            # Flush any previous file.
            if current_path is not None:
                files[current_path] = "\n".join(current_content).rstrip("\n")
                current_content = []

            # Parse path between markers.
            header = line.strip()
            inner = header[len("===FILE:") : -3].strip()
            current_path = inner
            continue

        if line.strip() == "===END FILE===":
            if current_path is not None:
                files[current_path] = "\n".join(current_content).rstrip("\n")
                current_path = None
                current_content = []
            continue

        if current_path is not None:
            current_content.append(raw_line)

    # Flush last file if unterminated (defensive).
    if current_path is not None:
        files[current_path] = "\n".join(current_content).rstrip("\n")

    # Filter out any empty paths.
    return {p: c for p, c in files.items() if p}