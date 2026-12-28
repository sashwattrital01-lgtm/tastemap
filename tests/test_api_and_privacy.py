"""API tests for both clean-clone benchmark_only mode and full local mode, plus privacy gates."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tastemap import config, models, pipeline, privacy
from tastemap.service import create_app
from tests.test_evaluation_and_models import make_synthetic_dataset


def _build_synthetic_full_paths(tmp_path: Path) -> config.AppPaths:
    movies_df, ratings_df = make_synthetic_dataset()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    movies_df.to_csv(raw_dir / "movies.csv", index=False)
    ratings_df.to_csv(raw_dir / "ratings.csv", index=False)
    (raw_dir / "tags.csv").write_text("userId,movieId,tag,timestamp\n", "utf-8")
    (raw_dir / "links.csv").write_text("movieId,imdbId,tmdbId\n", "utf-8")
    (raw_dir / "README.txt").write_text("synthetic\n", "utf-8")

    from tastemap import bootstrap

    hashes = {
        name: bootstrap.compute_file_hashes(raw_dir / name)[2]
        for name in config.REQUIRED_DATA_FILES
    }
    manifest = bootstrap.RawDatasetManifest(
        schema_version=bootstrap.MANIFEST_SCHEMA_VERSION,
        dataset_name=config.DATASET_NAME,
        source_url=config.DATASET_SOURCE_URL,
        archive_bytes=100,
        archive_md5="a" * 32,
        archive_sha256="b" * 64,
        file_sha256=hashes,
        n_movies=len(movies_df),
        n_ratings=len(ratings_df),
        n_users=int(ratings_df["userId"].nunique()),
        min_timestamp=int(ratings_df["timestamp"].min()),
        max_timestamp=int(ratings_df["timestamp"].max()),
        verified_at_utc="2026-01-01T00:00:00+00:00",
    )
    (raw_dir / bootstrap.MANIFEST_FILENAME).write_text(json.dumps(manifest.to_dict()), "utf-8")

    paths = config.AppPaths(
        benchmark_path=tmp_path / "artifacts" / "benchmark.json",
        raw_data_dir=raw_dir,
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "local" / "model",
    )
    pipeline.build_artifacts(paths, seed=42, train_fraction=0.7, bootstrap_samples=40)
    return paths


def test_benchmark_only_clean_clone_mode_zero_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_paths = _build_synthetic_full_paths(tmp_path)
    # Point to benchmark.json only; no raw_data_dir or model_dir exists.
    clean_paths = config.AppPaths(
        benchmark_path=full_paths.benchmark_path,
        raw_data_dir=tmp_path / "absent_raw",
        cache_dir=tmp_path / "absent_cache",
        model_dir=tmp_path / "absent_model",
    )

    def _forbid_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Network access must never happen during serving")

    monkeypatch.setattr(httpx.Client, "stream", _forbid_network)
    client = TestClient(create_app(clean_paths))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["mode"] == "benchmark_only"
    assert health.json()["local_model_ready"] is False
    assert health.json()["benchmark_ready"] is True

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert meta.json()["bootstrap_required"] is True
    assert meta.json()["catalog_movie_count"] is None

    algos = client.get("/api/algorithms")
    assert algos.status_code == 200
    assert {a["name"] for a in algos.json()["algorithms"]} == set(config.ALGORITHMS)

    controls = client.get("/api/controls")
    assert controls.status_code == 200
    assert controls.json()["k_control"]["max"] == 50

    bench = client.get("/api/benchmark")
    assert bench.status_code == 200
    assert bench.json()["dataset_name"] == config.DATASET_NAME

    slices = client.get("/api/benchmark/slices?split=global_chronological_strict")
    assert slices.status_code == 200
    assert len(slices.json()["slices"]) == len(config.PRIMARY_SLICES)

    cmp_resp = client.get(
        "/api/benchmark/compare?slice=all_warm&k=10&baseline=popularity"
        "&split=global_chronological_strict"
    )
    assert cmp_resp.status_code == 200
    body = cmp_resp.json()
    assert len(body["rows"]) == 3
    pop_row = next(r for r in body["rows"] if r["algorithm"] == "popularity")
    assert pop_row["recall_delta_vs_baseline"] == 0.0
    assert pop_row["ndcg_delta_vs_baseline"] == 0.0

    # Secondary sensitivity split is queryable too.
    sens_resp = client.get(
        "/api/benchmark/compare?slice=all_warm&k=10&baseline=popularity"
        "&split=per_user_chronological"
    )
    assert sens_resp.status_code == 200
    assert sens_resp.json()["split"] == "per_user_chronological"

    assert client.get("/api/benchmark/compare?slice=unknown&k=10").status_code == 422
    assert client.get("/api/benchmark/compare?slice=all_warm&k=7").status_code == 422

    tradeoff = client.get("/api/benchmark/tradeoff?k=10&algorithm=factorization")
    assert tradeoff.status_code == 200
    assert len(tradeoff.json()["points"]) == len(config.TRADEOFF_GRID) ** 2
    assert client.get("/api/benchmark/tradeoff?k=9").status_code == 422

    # Interactive endpoints fail visibly with 503 + local_model_unavailable.
    for method, url, payload in (
        ("GET", "/api/movies/genres", None),
        ("GET", "/api/movies/search?q=orbit", None),
        ("GET", "/api/movies/1", None),
        ("POST", "/api/recommend", {"seed_movie_ids": [1]}),
    ):
        resp = client.request(method, url, json=payload)
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "local_model_unavailable"


def test_full_local_mode_endpoints_and_validation(tmp_path: Path) -> None:
    paths = _build_synthetic_full_paths(tmp_path)
    client = TestClient(create_app(paths))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["mode"] == "full"
    assert health.json()["local_model_ready"] is True

    genres = client.get("/api/movies/genres")
    assert genres.status_code == 200
    assert any(g["genre"] == "Sci-Fi" for g in genres.json()["genres"])

    search = client.get("/api/movies/search?q=orbit&genre=Sci-Fi&limit=5")
    assert search.status_code == 200
    assert search.json()["total_matches"] == 12
    assert len(search.json()["items"]) == 5

    movie = client.get("/api/movies/1")
    assert movie.status_code == 200
    assert movie.json()["movie_id"] == 1
    assert client.get("/api/movies/999999").status_code == 404

    rec = client.post(
        "/api/recommend",
        json={
            "seed_movie_ids": [1, 2],
            "algorithm": "factorization",
            "novelty": 0.3,
            "diversity": 0.4,
            "k": 6,
        },
    )
    assert rec.status_code == 200
    data = rec.json()
    assert len(data["recommendations"]) == 6
    assert data["recommendations"][0]["matched_seeds"]
    assert all(r["movie_id"] not in (1, 2) for r in data["recommendations"])

    # Unknown seed -> 404; invalid controls/extra field -> 422.
    assert client.post("/api/recommend", json={"seed_movie_ids": [888888]}).status_code == 404
    assert (
        client.post("/api/recommend", json={"seed_movie_ids": [1], "novelty": 1.5}).status_code
        == 422
    )
    assert (
        client.post("/api/recommend", json={"seed_movie_ids": [1], "extra_key": True}).status_code
        == 422
    )


def test_corrupt_artifacts_fail_visibly(tmp_path: Path) -> None:
    paths = _build_synthetic_full_paths(tmp_path)

    # Corrupt local model catalog JSON -> degraded 503, never silently falls back to benchmark_only.
    (paths.model_dir / models.MODEL_CATALOG_FILENAME).write_text("[]\n", "utf-8")
    client_bad_model = TestClient(create_app(paths))
    h1 = client_bad_model.get("/api/health")
    assert h1.status_code == 503
    assert h1.json()["detail"]["status"] == "degraded"
    r1 = client_bad_model.post("/api/recommend", json={"seed_movie_ids": [1]})
    assert r1.status_code == 503
    assert r1.json()["detail"]["code"] == "local_model_corrupt"

    # Corrupt benchmark.json -> degraded 503 and benchmark endpoints fail visibly.
    paths.benchmark_path.write_text("{not json", "utf-8")
    client_bad_bench = TestClient(create_app(paths))
    h2 = client_bad_bench.get("/api/health")
    assert h2.status_code == 503
    assert h2.json()["detail"]["benchmark_ready"] is False
    b2 = client_bad_bench.get("/api/benchmark")
    assert b2.status_code == 503
    assert b2.json()["detail"]["code"] == "benchmark_corrupt"


def test_real_committed_benchmark_privacy_and_schema() -> None:
    bench_path = config.REPO_ROOT / "artifacts" / "benchmark.json"
    if not bench_path.is_file():
        pytest.skip("artifacts/benchmark.json not generated yet")
    pipeline.load_verified_benchmark(bench_path)

    raw_movies_path = config.REPO_ROOT / "data" / "raw" / config.DATASET_NAME / "movies.csv"
    movies_df = (
        pd.read_csv(raw_movies_path, encoding="utf-8") if raw_movies_path.is_file() else None
    )
    violations = privacy.verify_artifact_file_privacy(bench_path, movies_df=movies_df)
    assert violations == []

    # Guard against re-ranking regressions: diversity/novelty dials must move real sweep metrics.
    art = pipeline.load_verified_benchmark(bench_path)
    p00 = next(
        p
        for p in art.tradeoff_sweep
        if p.algorithm == "factorization" and p.novelty_weight == 0.0 and p.diversity_weight == 0.0
    )
    p01 = next(
        p
        for p in art.tradeoff_sweep
        if p.algorithm == "factorization" and p.novelty_weight == 0.0 and p.diversity_weight == 1.0
    )
    p10 = next(
        p
        for p in art.tradeoff_sweep
        if p.algorithm == "factorization" and p.novelty_weight == 1.0 and p.diversity_weight == 0.0
    )
    assert p01.diversity_at_k > p00.diversity_at_k
    assert p10.novelty_at_k_bits > p00.novelty_at_k_bits


def test_privacy_scanner_catches_leaks() -> None:
    fake_movies = pd.DataFrame(
        [{"movieId": 1, "title": "Secret Synthetic Title (1999)", "genres": "Drama"}]
    )
    violations = privacy.scan_text_for_source_records(
        '{"note": "Secret Synthetic Title (1999) and userId,movieId,rating,timestamp"}',
        movies_df=fake_movies,
    )
    assert len(violations) == 2
    key_violations = privacy.scan_json_keys({"nested": [{"movie_id": 123, "title": "x"}]})
    assert len(key_violations) == 2


def test_real_local_mode_smoke_when_present() -> None:
    paths = config.AppPaths.from_env()
    if not (paths.benchmark_path.is_file() and paths.model_dir.exists()):
        pytest.skip("Local MovieLens data not bootstrapped in this environment")
    client = TestClient(create_app(paths))
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["mode"] == "full"

    search = client.get("/api/movies/search?q=&limit=5")
    assert search.status_code == 200
    top_ids = [item["movie_id"] for item in search.json()["items"][:2]]
    assert len(top_ids) == 2

    rec = client.post(
        "/api/recommend",
        json={
            "seed_movie_ids": top_ids,
            "algorithm": "factorization",
            "novelty": 0.25,
            "diversity": 0.25,
            "k": 10,
        },
    )
    assert rec.status_code == 200
    body = rec.json()
    assert len(body["recommendations"]) == 10
    assert all(r["movie_id"] not in top_ids for r in body["recommendations"])
