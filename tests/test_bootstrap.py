"""Tests for verified local bootstrap, zip safety guards, and CSV validation."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from tastemap import bootstrap, config


def _make_sample_csvs() -> dict[str, str]:
    return {
        "movies.csv": (
            "movieId,title,genres\n"
            "1,Alpha Film (2001),Action|Sci-Fi\n"
            "2,Beta Film (2002),Drama|Romance\n"
            "3,Gamma Film (2003),Comedy\n"
        ),
        "ratings.csv": (
            "userId,movieId,rating,timestamp\n"
            "10,1,4.5,1000\n"
            "10,2,3.0,1010\n"
            "20,1,4.0,1020\n"
            "20,3,5.0,1030\n"
        ),
        "tags.csv": "userId,movieId,tag,timestamp\n10,1,great,1005\n",
        "links.csv": "movieId,imdbId,tmdbId\n1,0000001,100\n2,0000002,200\n3,0000003,300\n",
        "README.txt": "Sample synthetic test README.\n",
    }


def _write_valid_zip(zip_path: Path, files: dict[str, str] | None = None) -> tuple[int, str, str]:
    payloads = files if files is not None else _make_sample_csvs()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in payloads.items():
            zf.writestr(f"{config.EXPECTED_ARCHIVE_PREFIX}{name}", content.encode("utf-8"))
    return bootstrap.compute_file_hashes(zip_path)


def test_bootstrap_from_local_zip_and_verify(tmp_path: Path) -> None:
    zip_path = tmp_path / "sample.zip"
    size, md5_hex, sha_hex = _write_valid_zip(zip_path)
    paths = config.AppPaths(
        benchmark_path=tmp_path / "artifacts" / "benchmark.json",
        raw_data_dir=tmp_path / "data" / "raw" / config.DATASET_NAME,
        cache_dir=tmp_path / ".cache" / "movielens",
        model_dir=tmp_path / "data" / "local" / "model",
    )

    manifest = bootstrap.bootstrap_dataset(
        paths,
        local_zip=zip_path,
        expected_bytes=size,
        expected_md5=md5_hex,
        expected_sha256=sha_hex,
    )
    assert manifest.n_movies == 3
    assert manifest.n_ratings == 4
    assert manifest.n_users == 2
    assert manifest.archive_sha256 == sha_hex

    movies, ratings, verified = bootstrap.load_validated_dataframes(paths.raw_data_dir)
    assert len(movies) == 3
    assert len(ratings) == 4
    assert verified.archive_md5 == md5_hex

    # Tamper a cached CSV and confirm verification fails visibly.
    (paths.raw_data_dir / "ratings.csv").write_text("userId,movieId,rating,timestamp\n", "utf-8")
    with pytest.raises(bootstrap.DataIntegrityError, match="Checksum mismatch"):
        bootstrap.verify_cached_dataset(paths.raw_data_dir)


def test_verify_archive_rejects_mismatched_digests(tmp_path: Path) -> None:
    zip_path = tmp_path / "sample.zip"
    size, md5_hex, sha_hex = _write_valid_zip(zip_path)

    with pytest.raises(bootstrap.DataIntegrityError, match="size mismatch"):
        bootstrap.verify_archive(
            zip_path, expected_bytes=size + 1, expected_md5=md5_hex, expected_sha256=sha_hex
        )
    with pytest.raises(bootstrap.DataIntegrityError, match="MD5 mismatch"):
        bootstrap.verify_archive(
            zip_path, expected_bytes=size, expected_md5="0" * 32, expected_sha256=sha_hex
        )
    with pytest.raises(bootstrap.DataIntegrityError, match="SHA-256 mismatch"):
        bootstrap.verify_archive(
            zip_path, expected_bytes=size, expected_md5=md5_hex, expected_sha256="f" * 64
        )


@pytest.mark.parametrize(
    "bad_name,match",
    [
        ("../evil.csv", "Unexpected zip member prefix|Unsafe zip member path"),
        ("ml-latest-small/../evil.csv", "Unsafe zip member path"),
        ("ml-latest-small/unexpected.csv", "Unexpected file"),
        ("other-dir/ratings.csv", "Unexpected zip member prefix"),
    ],
)
def test_extract_verified_zip_rejects_unsafe_members(
    tmp_path: Path, bad_name: str, match: str
) -> None:
    zip_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(bad_name, b"bad")
    with pytest.raises(bootstrap.DataIntegrityError, match=match):
        bootstrap.extract_verified_zip(zip_path, tmp_path / "out")


def test_validate_zip_member_rejects_backslash_directly() -> None:
    info = zipfile.ZipInfo("placeholder")
    info.filename = "ml-latest-small\\ratings.csv"
    with pytest.raises(bootstrap.DataIntegrityError, match="Backslash"):
        bootstrap._validate_zip_member(info, config.EXPECTED_ARCHIVE_PREFIX)


def test_extract_verified_zip_rejects_symlink_and_size_limit(tmp_path: Path) -> None:
    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        info = zipfile.ZipInfo(f"{config.EXPECTED_ARCHIVE_PREFIX}ratings.csv")
        info.create_system = 3
        info.external_attr = (0o120777) << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(bootstrap.DataIntegrityError, match="Symlink"):
        bootstrap.extract_verified_zip(sym_zip, tmp_path / "out_sym")

    big_zip = tmp_path / "big.zip"
    _write_valid_zip(big_zip)
    with pytest.raises(bootstrap.DataIntegrityError, match="maximum allowed extracted size"):
        bootstrap.extract_verified_zip(big_zip, tmp_path / "out_big", max_bytes=32)


@pytest.mark.parametrize(
    "override_ratings,match",
    [
        ("userId,movieId,rating,timestamp\n10,1,5.5,1000\n", "within \\[0.5, 5.0\\]"),
        ("userId,movieId,rating,timestamp\n10,1,4.2,1000\n", "0.5-star increments"),
        (
            "userId,movieId,rating,timestamp\n10,1,4.0,1000\n10,1,5.0,1001\n",
            "duplicate",
        ),
        ("userId,movieId,rating,timestamp\n10,999,4.0,1000\n", "missing from movies.csv"),
    ],
)
def test_validate_raw_csvs_rejects_corrupt_ratings(
    tmp_path: Path, override_ratings: str, match: str
) -> None:
    files = _make_sample_csvs()
    files["ratings.csv"] = override_ratings
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    for name, body in files.items():
        (data_dir / name).write_text(body, "utf-8")
    with pytest.raises(bootstrap.DataIntegrityError, match=match):
        bootstrap.validate_raw_csvs(data_dir)


def test_verify_cached_dataset_missing_fails_cleanly(tmp_path: Path) -> None:
    with pytest.raises(bootstrap.DatasetUnavailableError, match="not bootstrapped"):
        bootstrap.verify_cached_dataset(tmp_path / "nonexistent")


def test_verify_cached_dataset_rejects_bad_manifest_json(tmp_path: Path) -> None:
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    (data_dir / bootstrap.MANIFEST_FILENAME).write_text("{corrupt", "utf-8")
    with pytest.raises(bootstrap.DataIntegrityError, match="Corrupt dataset manifest"):
        bootstrap.verify_cached_dataset(data_dir)

    # Valid JSON but wrong schema version.
    bad_manifest = {
        "schema_version": "9.9.9",
        "dataset_name": config.DATASET_NAME,
        "source_url": config.DATASET_SOURCE_URL,
        "archive_bytes": 1,
        "archive_md5": "a",
        "archive_sha256": hashlib.sha256(b"a").hexdigest(),
        "file_sha256": {},
        "n_movies": 1,
        "n_ratings": 1,
        "n_users": 1,
        "min_timestamp": 1,
        "max_timestamp": 2,
        "verified_at_utc": "2026-01-01T00:00:00+00:00",
    }
    (data_dir / bootstrap.MANIFEST_FILENAME).write_text(json.dumps(bad_manifest), "utf-8")
    with pytest.raises(bootstrap.DataIntegrityError, match="Unsupported dataset manifest"):
        bootstrap.verify_cached_dataset(data_dir)
