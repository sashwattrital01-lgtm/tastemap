"""Zero-redistribution privacy guardrails for public TasteMap artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

FORBIDDEN_ARTIFACT_KEYS = frozenset(
    {
        "movie_id",
        "movieid",
        "user_id",
        "userid",
        "imdb_id",
        "imdbid",
        "tmdb_id",
        "tmdbid",
        "title",
        "titles",
        "raw_title",
        "tag",
        "tags",
        "history",
        "user_history",
        "user_histories",
        "ratings_rows",
        "seed_movie_ids",
    }
)

FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"\buserId\s*,\s*movieId\s*,\s*rating\s*,\s*timestamp\b", re.IGNORECASE),
    re.compile(r"\bmovieId\s*,\s*title\s*,\s*genres\b", re.IGNORECASE),
    re.compile(r"\bmovieId\s*,\s*imdbId\s*,\s*tmdbId\b", re.IGNORECASE),
    re.compile(r"\buserId\s*,\s*movieId\s*,\s*tag\s*,\s*timestamp\b", re.IGNORECASE),
)

_WINDOWS_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s]+", re.IGNORECASE)
_POSIX_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s]+")


def _walk_keys(obj: Any, path: str = "$") -> list[str]:
    violations: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            norm = str(key).strip().lower()
            if norm in FORBIDDEN_ARTIFACT_KEYS:
                violations.append(f"Forbidden key {key!r} at {path}")
            violations.extend(_walk_keys(value, f"{path}.{key}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            violations.extend(_walk_keys(item, f"{path}[{idx}]"))
    return violations


def scan_json_keys(payload: Any) -> list[str]:
    """Return violations for any record-level or ID-bearing JSON key."""
    return _walk_keys(payload)


def scan_text_for_source_records(
    text: str,
    movies_df: pd.DataFrame | None = None,
    *,
    check_local_paths: bool = True,
) -> list[str]:
    """Scan serialized artifact or documentation text for MovieLens records or local paths."""
    violations: list[str] = []
    for pattern in FORBIDDEN_TEXT_PATTERNS:
        if pattern.search(text):
            violations.append(f"Matched forbidden CSV header pattern: {pattern.pattern}")

    if check_local_paths:
        if _WINDOWS_USER_PATH_RE.search(text):
            violations.append("Detected local Windows user path")
        if _POSIX_HOME_PATH_RE.search(text):
            violations.append("Detected local POSIX home path")

    if movies_df is not None and not movies_df.empty:
        lowered = text.lower()
        # Check exact MovieLens "Title (Year)" entries (very high precision, zero false positives).
        checked = 0
        for raw_title in movies_df["title"].astype(str):
            title = raw_title.strip()
            if len(title) >= 8 and "(" in title and title.endswith(")"):
                checked += 1
                if title.lower() in lowered:
                    violations.append(f"Detected exact MovieLens title string (len={len(title)})")
                    if len(violations) >= 10:
                        return violations
        # Also ensure no long raw tag strings weren't accidentally dumped: handled via key scan.
        _ = checked

    return violations


def verify_artifact_file_privacy(
    artifact_path: Path,
    movies_df: pd.DataFrame | None = None,
) -> list[str]:
    """Validate that a JSON aggregate artifact contains zero source records or local paths."""
    raw_text = artifact_path.read_text(encoding="utf-8")
    violations = scan_text_for_source_records(raw_text, movies_df=movies_df, check_local_paths=True)
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [f"Artifact is not valid JSON: {exc}"]
    violations.extend(scan_json_keys(payload))
    return violations
