"""Verified local bootstrap and cache validation for official MovieLens ml-latest-small."""

from __future__ import annotations

import hashlib
import json
import shutil
import ssl
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import certifi
import httpx
import numpy as np
import pandas as pd

from tastemap import config

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "1.0.0"
CHUNK_SIZE = 1024 * 64


class DatasetUnavailableError(RuntimeError):
    """Raised when the local MovieLens dataset is absent and network fetch is not requested."""


class DataIntegrityError(ValueError):
    """Raised when a downloaded archive, cache manifest, or CSV fails validation."""


@dataclass(frozen=True)
class RawDatasetManifest:
    """Validated metadata stored beside extracted local CSVs (never committed to Git)."""

    schema_version: str
    dataset_name: str
    source_url: str
    archive_bytes: int
    archive_md5: str
    archive_sha256: str
    file_sha256: dict[str, str]
    n_movies: int
    n_ratings: int
    n_users: int
    min_timestamp: int
    max_timestamp: int
    verified_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_name": self.dataset_name,
            "source_url": self.source_url,
            "archive_bytes": self.archive_bytes,
            "archive_md5": self.archive_md5,
            "archive_sha256": self.archive_sha256,
            "file_sha256": self.file_sha256,
            "n_movies": self.n_movies,
            "n_ratings": self.n_ratings,
            "n_users": self.n_users,
            "min_timestamp": self.min_timestamp,
            "max_timestamp": self.max_timestamp,
            "verified_at_utc": self.verified_at_utc,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RawDatasetManifest:
        try:
            file_sha256 = payload["file_sha256"]
            if not isinstance(file_sha256, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in file_sha256.items()
            ):
                raise ValueError("file_sha256 must be a string-to-string mapping")
            return cls(
                schema_version=str(payload["schema_version"]),
                dataset_name=str(payload["dataset_name"]),
                source_url=str(payload["source_url"]),
                archive_bytes=int(payload["archive_bytes"]),
                archive_md5=str(payload["archive_md5"]),
                archive_sha256=str(payload["archive_sha256"]),
                file_sha256=dict(file_sha256),
                n_movies=int(payload["n_movies"]),
                n_ratings=int(payload["n_ratings"]),
                n_users=int(payload["n_users"]),
                min_timestamp=int(payload["min_timestamp"]),
                max_timestamp=int(payload["max_timestamp"]),
                verified_at_utc=str(payload["verified_at_utc"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataIntegrityError(f"Invalid dataset manifest schema: {exc}") from exc


def compute_file_hashes(path: Path) -> tuple[int, str, str]:
    """Return (byte_size, md5_hex, sha256_hex) for a local file."""
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            size += len(chunk)
            md5.update(chunk)
            sha256.update(chunk)
    return size, md5.hexdigest(), sha256.hexdigest()


def verify_archive(
    archive_path: Path,
    *,
    expected_bytes: int | None = config.EXPECTED_ARCHIVE_BYTES,
    expected_md5: str | None = config.EXPECTED_ARCHIVE_MD5,
    expected_sha256: str | None = config.EXPECTED_ARCHIVE_SHA256,
) -> tuple[int, str, str]:
    """Verify archive size, MD5, and SHA-256 digests against pinned official metadata."""
    if not archive_path.is_file():
        raise DatasetUnavailableError(f"Archive not found: {archive_path.name}")
    size, md5_hex, sha256_hex = compute_file_hashes(archive_path)
    if expected_bytes is not None and size != expected_bytes:
        raise DataIntegrityError(
            f"Archive size mismatch: expected {expected_bytes} bytes, got {size}"
        )
    if expected_md5 is not None and md5_hex.lower() != expected_md5.lower():
        raise DataIntegrityError(f"Archive MD5 mismatch: expected {expected_md5}, got {md5_hex}")
    if expected_sha256 is not None and sha256_hex.lower() != expected_sha256.lower():
        raise DataIntegrityError(
            f"Archive SHA-256 mismatch: expected {expected_sha256}, got {sha256_hex}"
        )
    return size, md5_hex, sha256_hex


def download_archive(
    url: str,
    dest_path: Path,
    *,
    timeout_seconds: float = 60.0,
) -> Path:
    """Download the official MovieLens zip with strict TLS verification via certifi."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    try:
        with (
            httpx.Client(verify=ssl_ctx, follow_redirects=True, timeout=timeout_seconds) as client,
            client.stream("GET", url) as response,
        ):
            response.raise_for_status()
            with part_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=CHUNK_SIZE):
                    handle.write(chunk)
        part_path.replace(dest_path)
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download official MovieLens archive: {exc}") from exc
    return dest_path


def _validate_zip_member(info: zipfile.ZipInfo, prefix: str) -> str:
    """Reject traversal, symlinks, absolute paths, and unexpected archive entries."""
    name = info.filename
    if "\\" in name:
        raise DataIntegrityError(f"Backslash in zip member path: {name!r}")
    parsed = PurePosixPath(name)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise DataIntegrityError(f"Unsafe zip member path: {name!r}")
    # Reject Unix symlinks encoded in external_attr.
    mode = (info.external_attr >> 16) & 0o170000
    if mode == 0o120000:
        raise DataIntegrityError(f"Symlink entries are not permitted in zip: {name!r}")
    if info.is_dir():
        return ""
    if not name.startswith(prefix):
        raise DataIntegrityError(f"Unexpected zip member prefix: {name!r}")
    rel = name[len(prefix) :]
    if "/" in rel or rel not in config.REQUIRED_DATA_FILES:
        raise DataIntegrityError(f"Unexpected file inside MovieLens archive: {name!r}")
    return rel


def extract_verified_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    prefix: str = config.EXPECTED_ARCHIVE_PREFIX,
    max_bytes: int = config.MAX_EXTRACTED_BYTES,
) -> dict[str, str]:
    """Safely extract expected MovieLens files into dest_dir and return SHA-256 map."""
    if not zipfile.is_zipfile(zip_path):
        raise DataIntegrityError("Archive is not a valid ZIP file")

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tastemap_extract_", dir=dest_dir.parent) as tmp_str:
        staging = Path(tmp_str)
        extracted_files: dict[str, str] = {}
        total_bytes = 0

        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                rel = _validate_zip_member(info, prefix)
                if not rel:
                    continue
                total_bytes += info.file_size
                if total_bytes > max_bytes:
                    raise DataIntegrityError(
                        f"Archive exceeds maximum allowed extracted size ({max_bytes} bytes)"
                    )
                target = (staging / rel).resolve()
                if target.parent != staging.resolve():
                    raise DataIntegrityError(f"Resolved path escaped staging directory: {rel!r}")
                written = 0
                sha = hashlib.sha256()
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while chunk := src.read(CHUNK_SIZE):
                        written += len(chunk)
                        if written > max_bytes:
                            raise DataIntegrityError("Extracted member exceeded size limit")
                        sha.update(chunk)
                        dst.write(chunk)
                extracted_files[rel] = sha.hexdigest()

        missing = set(config.REQUIRED_DATA_FILES) - set(extracted_files)
        if missing:
            raise DataIntegrityError(f"Archive missing required files: {sorted(missing)}")

        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.move(str(staging), str(dest_dir))
    return extracted_files


def validate_raw_csvs(data_dir: Path) -> dict[str, int]:
    """Validate schema, types, rating ranges, uniqueness, and referential integrity."""
    for filename in config.REQUIRED_DATA_FILES:
        if not (data_dir / filename).is_file():
            raise DataIntegrityError(f"Missing required dataset file: {filename}")

    movies_path = data_dir / "movies.csv"
    ratings_path = data_dir / "ratings.csv"
    tags_path = data_dir / "tags.csv"
    links_path = data_dir / "links.csv"

    movies = pd.read_csv(movies_path, encoding="utf-8")
    expected_movie_cols = ["movieId", "title", "genres"]
    if list(movies.columns) != expected_movie_cols:
        raise DataIntegrityError(f"Unexpected movies.csv columns: {list(movies.columns)}")
    if movies.empty:
        raise DataIntegrityError("movies.csv is empty")
    if (
        movies["movieId"].isna().any()
        or movies["title"].isna().any()
        or movies["genres"].isna().any()
    ):
        raise DataIntegrityError("movies.csv contains null values in required columns")
    if not pd.api.types.is_integer_dtype(movies["movieId"]):
        raise DataIntegrityError("movies.csv movieId must be integer")
    if (movies["movieId"] <= 0).any():
        raise DataIntegrityError("movies.csv movieId must be positive")
    if movies["movieId"].duplicated().any():
        raise DataIntegrityError("movies.csv contains duplicate movieId entries")

    ratings = pd.read_csv(ratings_path, encoding="utf-8")
    expected_rating_cols = ["userId", "movieId", "rating", "timestamp"]
    if list(ratings.columns) != expected_rating_cols:
        raise DataIntegrityError(f"Unexpected ratings.csv columns: {list(ratings.columns)}")
    if ratings.empty:
        raise DataIntegrityError("ratings.csv is empty")
    if ratings.isna().any().any():
        raise DataIntegrityError("ratings.csv contains null values")
    if not pd.api.types.is_integer_dtype(ratings["userId"]) or not pd.api.types.is_integer_dtype(
        ratings["movieId"]
    ):
        raise DataIntegrityError("ratings.csv userId and movieId must be integers")
    if not pd.api.types.is_integer_dtype(ratings["timestamp"]):
        raise DataIntegrityError("ratings.csv timestamp must be integer")
    if (ratings["userId"] <= 0).any() or (ratings["movieId"] <= 0).any():
        raise DataIntegrityError("ratings.csv IDs must be positive")
    if (ratings["timestamp"] <= 0).any():
        raise DataIntegrityError("ratings.csv timestamps must be positive")

    rating_values = ratings["rating"].to_numpy(dtype=np.float64)
    if not np.isfinite(rating_values).all():
        raise DataIntegrityError("ratings.csv contains non-finite ratings")
    if (rating_values < 0.5).any() or (rating_values > 5.0).any():
        raise DataIntegrityError("ratings.csv ratings must lie within [0.5, 5.0]")
    doubled = rating_values * 2.0
    if not np.allclose(doubled, np.round(doubled), atol=1e-9):
        raise DataIntegrityError("ratings.csv ratings must be in 0.5-star increments")

    if ratings.duplicated(subset=["userId", "movieId"]).any():
        raise DataIntegrityError("ratings.csv contains duplicate (userId, movieId) pairs")

    known_movies = set(movies["movieId"].tolist())
    unknown_movies = set(ratings["movieId"].tolist()) - known_movies
    if unknown_movies:
        raise DataIntegrityError(
            f"ratings.csv references {len(unknown_movies)} movieId(s) missing from movies.csv"
        )

    # Confirm auxiliary files are valid UTF-8 with expected headers (not loaded into model).
    tags_header = list(pd.read_csv(tags_path, nrows=0, encoding="utf-8").columns)
    if tags_header != ["userId", "movieId", "tag", "timestamp"]:
        raise DataIntegrityError(f"Unexpected tags.csv columns: {tags_header}")
    links_header = list(pd.read_csv(links_path, nrows=0, encoding="utf-8").columns)
    if links_header != ["movieId", "imdbId", "tmdbId"]:
        raise DataIntegrityError(f"Unexpected links.csv columns: {links_header}")

    return {
        "n_movies": len(movies),
        "n_ratings": len(ratings),
        "n_users": int(ratings["userId"].nunique()),
        "min_timestamp": int(ratings["timestamp"].min()),
        "max_timestamp": int(ratings["timestamp"].max()),
    }


def verify_cached_dataset(data_dir: Path) -> RawDatasetManifest:
    """Verify the local extracted dataset matches its manifest SHA-256 hashes."""
    if not data_dir.exists():
        raise DatasetUnavailableError(
            "Local MovieLens dataset is not bootstrapped. Run `tastemap bootstrap` first."
        )
    manifest_path = data_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise DataIntegrityError(
            "Local dataset directory exists without manifest.json; "
            "run `tastemap bootstrap --force`."
        )
    try:
        raw_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataIntegrityError(f"Corrupt dataset manifest JSON: {exc}") from exc

    manifest = RawDatasetManifest.from_dict(raw_payload)
    if manifest.schema_version != MANIFEST_SCHEMA_VERSION:
        raise DataIntegrityError(
            f"Unsupported dataset manifest schema version: {manifest.schema_version}"
        )
    if manifest.dataset_name != config.DATASET_NAME:
        raise DataIntegrityError(f"Unexpected dataset name in manifest: {manifest.dataset_name}")

    for filename in config.REQUIRED_DATA_FILES:
        file_path = data_dir / filename
        if not file_path.is_file():
            raise DataIntegrityError(f"Cached dataset missing required file: {filename}")
        expected_hash = manifest.file_sha256.get(filename)
        if not expected_hash:
            raise DataIntegrityError(f"Manifest missing SHA-256 digest for {filename}")
        _, _, actual_hash = compute_file_hashes(file_path)
        if actual_hash != expected_hash:
            raise DataIntegrityError(f"Checksum mismatch for cached dataset file: {filename}")

    return manifest


def bootstrap_dataset(
    paths: config.AppPaths | None = None,
    *,
    local_zip: Path | None = None,
    force: bool = False,
    expected_bytes: int | None = config.EXPECTED_ARCHIVE_BYTES,
    expected_md5: str | None = config.EXPECTED_ARCHIVE_MD5,
    expected_sha256: str | None = config.EXPECTED_ARCHIVE_SHA256,
) -> RawDatasetManifest:
    """Ensure a verified local copy of official MovieLens ml-latest-small exists on disk."""
    app_paths = paths or config.AppPaths.from_env()
    if not force:
        try:
            return verify_cached_dataset(app_paths.raw_data_dir)
        except DatasetUnavailableError:
            pass

    archive_path = app_paths.cache_dir / config.EXPECTED_ARCHIVE_FILENAME
    if local_zip is not None:
        size, md5_hex, sha256_hex = verify_archive(
            local_zip,
            expected_bytes=expected_bytes,
            expected_md5=expected_md5,
            expected_sha256=expected_sha256,
        )
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_zip, archive_path)
    else:
        need_download = force or not archive_path.is_file()
        if not need_download:
            try:
                size, md5_hex, sha256_hex = verify_archive(
                    archive_path,
                    expected_bytes=expected_bytes,
                    expected_md5=expected_md5,
                    expected_sha256=expected_sha256,
                )
            except DataIntegrityError:
                need_download = True
        if need_download:
            download_archive(config.DATASET_SOURCE_URL, archive_path)
            size, md5_hex, sha256_hex = verify_archive(
                archive_path,
                expected_bytes=expected_bytes,
                expected_md5=expected_md5,
                expected_sha256=expected_sha256,
            )

    file_sha256 = extract_verified_zip(archive_path, app_paths.raw_data_dir)
    stats = validate_raw_csvs(app_paths.raw_data_dir)
    manifest = RawDatasetManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        dataset_name=config.DATASET_NAME,
        source_url=config.DATASET_SOURCE_URL,
        archive_bytes=size,
        archive_md5=md5_hex,
        archive_sha256=sha256_hex,
        file_sha256=file_sha256,
        n_movies=stats["n_movies"],
        n_ratings=stats["n_ratings"],
        n_users=stats["n_users"],
        min_timestamp=stats["min_timestamp"],
        max_timestamp=stats["max_timestamp"],
        verified_at_utc=datetime.now(UTC).isoformat(),
    )
    manifest_path = app_paths.raw_data_dir / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", "utf-8"
    )
    return manifest


def load_validated_dataframes(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, RawDatasetManifest]:
    """Verify the cached raw dataset and return (movies_df, ratings_df, manifest)."""
    manifest = verify_cached_dataset(data_dir)
    validate_raw_csvs(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv", encoding="utf-8")
    ratings = pd.read_csv(data_dir / "ratings.csv", encoding="utf-8")
    return movies, ratings, manifest
