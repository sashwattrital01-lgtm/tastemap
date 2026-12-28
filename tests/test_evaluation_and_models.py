"""Tests for chronological splits, ranking metrics, model consistency, and re-ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tastemap import bootstrap, config, evaluation, models, pipeline


def make_synthetic_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic synthetic movie dataset with clear genre/cluster structure."""
    movies_rows = []
    # Cluster A: Action/Sci-Fi (1..12)
    for i in range(1, 13):
        movies_rows.append(
            {"movieId": i, "title": f"Orbit {i} (200{i % 10})", "genres": "Action|Sci-Fi"}
        )
    # Cluster B: Drama/Romance (13..24)
    for i in range(13, 25):
        movies_rows.append(
            {"movieId": i, "title": f"Harbor {i} (201{i % 10})", "genres": "Drama|Romance"}
        )
    # Cluster C: Comedy/Animation (25..36)
    for i in range(25, 37):
        movies_rows.append(
            {"movieId": i, "title": f"Beacon {i} (201{i % 10})", "genres": "Comedy|Animation"}
        )
    # Cluster D: Documentary/History niche tail items (37..42)
    for i in range(37, 43):
        movies_rows.append({"movieId": i, "title": f"Archive {i} (2020)", "genres": "Documentary"})
    # Unrated cold catalog movie (999)
    movies_rows.append({"movieId": 999, "title": "Unrated Mirage (2022)", "genres": "Mystery"})
    movies_df = pd.DataFrame(movies_rows)

    rows = []
    ts = 1_000_000
    # 18 warm users (6 per cluster) with ratings spanning both train and test windows.
    for u in range(1, 19):
        cluster = (u - 1) // 6
        start_m = cluster * 12 + 1
        # Train period positives inside cluster + a few negatives outside.
        for offset in range(7):
            rows.append({"userId": u, "movieId": start_m + offset, "rating": 5.0, "timestamp": ts})
            ts += 10
        other_m = ((cluster + 1) % 3) * 12 + 1
        rows.append({"userId": u, "movieId": other_m, "rating": 2.0, "timestamp": ts})
        ts += 10
        # Give a couple users a niche documentary hit to enrich tail/diversity.
        if u % 3 == 0:
            rows.append({"userId": u, "movieId": 37 + (u % 6), "rating": 4.5, "timestamp": ts})
            ts += 10

    # Push later timestamps so test window is strictly after train window.
    ts_test = ts + 5_000
    # Warm users rate remaining cluster movies in test window + 1 cold item (movieId=42).
    for u in range(1, 19):
        cluster = (u - 1) // 6
        start_m = cluster * 12 + 1
        for offset in range(7, 11):
            rows.append(
                {"userId": u, "movieId": start_m + offset, "rating": 4.5, "timestamp": ts_test}
            )
            ts_test += 10
    # Add 4 cold users appearing ONLY in the test window.
    for u in range(101, 105):
        rows.append({"userId": u, "movieId": 1, "rating": 5.0, "timestamp": ts_test})
        rows.append({"userId": u, "movieId": 42, "rating": 4.5, "timestamp": ts_test + 5})
        ts_test += 20

    ratings_df = pd.DataFrame(rows)
    return movies_df, ratings_df


def test_global_chronological_split_is_strict_and_rejects_flat_timestamps() -> None:
    _, ratings = make_synthetic_dataset()
    tr, te, cutoff = evaluation.split_global_chronological_strict(ratings, train_fraction=0.75)
    assert not tr.empty and not te.empty
    assert int(tr["timestamp"].max()) <= cutoff < int(te["timestamp"].min())
    assert len(tr) + len(te) == len(ratings)

    flat = ratings.copy()
    flat["timestamp"] = 12345
    with pytest.raises(ValueError, match="all timestamps are identical"):
        evaluation.split_global_chronological_strict(flat)


def test_ranking_metrics_hand_calculated_exact() -> None:
    # Hits at rank 1 (index 0) and rank 3 (index 2) out of 3 relevant items, k=4.
    top = np.array([10, 20, 30, 40], dtype=np.int32)
    rel = {10, 30, 99}
    recall, ndcg, hit_rate, precision = evaluation._compute_ranking_for_user(top, rel, k=4)
    assert recall == pytest.approx(2.0 / 3.0)
    assert hit_rate == 1.0
    assert precision == pytest.approx(2.0 / 4.0)
    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert ndcg == pytest.approx(expected_dcg / expected_idcg)


def test_rerank_formula_and_novelty_diversity_monotonicity() -> None:
    # 6 items: 4 identical-genre popular items with slightly higher base scores,
    # and 2 niche diverse-genre items close enough that MMR diversity re-ranks them.
    raw_scores = np.array([10.0, 9.5, 9.0, 8.5, 8.2, 8.0], dtype=np.float64)
    pos_counts = np.array([100, 90, 85, 80, 5, 4], dtype=np.int32)
    nov_bits, nov_norm = models.compute_novelty_bits(pos_counts, n_users=200)
    genres = [
        ("Action",),
        ("Action",),
        ("Action",),
        ("Action",),
        ("Documentary",),
        ("Animation",),
    ]
    genre_mat, _ = models.encode_genre_matrix(genres)
    ties = pos_counts.copy()

    base = models.rerank_candidates(
        raw_scores,
        excluded_indices=None,
        k=3,
        novelty=0.0,
        diversity=0.0,
        novelty_bits=nov_bits,
        novelty_norm=nov_norm,
        genre_matrix=genre_mat,
        tie_break_counts=ties,
    )
    high_nov = models.rerank_candidates(
        raw_scores,
        excluded_indices=None,
        k=3,
        novelty=1.0,
        diversity=0.0,
        novelty_bits=nov_bits,
        novelty_norm=nov_norm,
        genre_matrix=genre_mat,
        tie_break_counts=ties,
    )
    high_div = models.rerank_candidates(
        raw_scores,
        excluded_indices=None,
        k=3,
        novelty=0.0,
        diversity=1.0,
        novelty_bits=nov_bits,
        novelty_norm=nov_norm,
        genre_matrix=genre_mat,
        tie_break_counts=ties,
    )

    assert np.mean([x.novelty_bits for x in high_nov]) > np.mean([x.novelty_bits for x in base])
    base_ild = models.compute_intra_list_diversity(np.array([x.item_idx for x in base]), genre_mat)
    div_ild = models.compute_intra_list_diversity(
        np.array([x.item_idx for x in high_div]), genre_mat
    )
    assert div_ild > base_ild

    # Verify exact documented scoring identity for every returned item.
    for entry in high_div:
        expected = entry.base_score - entry.diversity_penalty
        assert entry.final_score == pytest.approx(expected, abs=1e-9)
    for entry in high_nov:
        w_n = config.NOVELTY_RERANK_SCALE * 1.0
        expected = (1.0 - w_n) * entry.base_score + w_n * entry.novelty_score
        assert entry.final_score == pytest.approx(expected, abs=1e-9)


def test_offline_and_online_bundle_consistency_and_cold_seeds(tmp_path: Path) -> None:
    movies_df, ratings_df = make_synthetic_dataset()
    bundle = models.build_local_bundle(
        movies_df,
        ratings_df,
        run_id="tm-synthetic00",
        dataset_name="synthetic",
        item_sim_shrink=5.0,
        svd_factors=8,
        seed=42,
    )
    # Persist and reload with manifest SHA-256 verification.
    model_dir = tmp_path / "model"
    models.save_local_bundle(bundle, model_dir)
    reloaded = models.load_local_bundle(model_dir)

    # Same ranking order from model.score_profile directly and LocalRecommenderBundle.recommend.
    seed_ids = [1, 2]
    seed_indices = np.array([reloaded.movie_id_to_idx[mid] for mid in seed_ids], dtype=np.int32)
    for algo in config.ALGORITHMS:
        resp = reloaded.recommend(
            seed_movie_ids=[*seed_ids, 1],  # duplicate seed should be deduplicated
            algorithm=algo,
            novelty=0.0,
            diversity=0.0,
            k=5,
        )
        assert resp.slate_summary.seed_count == 2
        assert all(r.movie_id not in seed_ids for r in resp.recommendations)
        raw, used_fb = reloaded.models.score_profile(algo, seed_indices)
        direct = models.rerank_candidates(
            raw,
            excluded_indices=seed_indices,
            k=5,
            novelty=0.0,
            diversity=0.0,
            novelty_bits=reloaded.models.novelty_bits,
            novelty_norm=reloaded.models.novelty_norm,
            genre_matrix=reloaded.models.genre_matrix,
            tie_break_counts=reloaded.models.rating_counts,
        )
        assert [r.movie_id for r in resp.recommendations] == [
            reloaded.catalog_items[e.item_idx].movie_id for e in direct
        ]
        assert resp.slate_summary.used_popularity_fallback is used_fb

    # All-cold seed (movie 999 has zero ratings) falls back cleanly to popularity.
    cold_resp = reloaded.recommend(
        seed_movie_ids=[999],
        algorithm="factorization",
        novelty=0.0,
        diversity=0.0,
        k=5,
    )
    assert cold_resp.slate_summary.used_popularity_fallback is True
    assert cold_resp.slate_summary.cold_seed_ids == [999]
    assert all(r.reason == "popular_baseline" for r in cold_resp.recommendations)


def test_pipeline_determinism_and_cold_item_ceiling(tmp_path: Path) -> None:
    movies_df, ratings_df = make_synthetic_dataset()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    movies_df.to_csv(raw_dir / "movies.csv", index=False)
    ratings_df.to_csv(raw_dir / "ratings.csv", index=False)
    (raw_dir / "tags.csv").write_text("userId,movieId,tag,timestamp\n", "utf-8")
    (raw_dir / "links.csv").write_text("movieId,imdbId,tmdbId\n", "utf-8")
    (raw_dir / "README.txt").write_text("synthetic\n", "utf-8")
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

    paths_a = config.AppPaths(
        benchmark_path=tmp_path / "run_a" / "benchmark.json",
        raw_data_dir=raw_dir,
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "run_a" / "model",
    )
    paths_b = config.AppPaths(
        benchmark_path=tmp_path / "run_b" / "benchmark.json",
        raw_data_dir=raw_dir,
        cache_dir=tmp_path / "cache",
        model_dir=tmp_path / "run_b" / "model",
    )

    res_a = pipeline.build_artifacts(paths_a, seed=42, train_fraction=0.7, bootstrap_samples=50)
    res_b = pipeline.build_artifacts(paths_b, seed=42, train_fraction=0.7, bootstrap_samples=50)

    assert paths_a.benchmark_path.read_text("utf-8") == paths_b.benchmark_path.read_text("utf-8")
    assert res_a.artifact.run_id == res_b.artifact.run_id
    assert res_a.artifact.split_summary.strict_time_separation is True
    assert res_a.artifact.cold_start_audit.cold_user_count == 4
    # Cold users must always have fallback_rate == 1.0 for every algorithm.
    cold_rows = [r for r in res_a.artifact.results if r.slice == "cold_user" and r.k == 10]
    assert len(cold_rows) == 3
    assert all(r.fallback_rate == 1.0 for r in cold_rows)
    # Warm recall cannot exceed the warm-item ceiling.
    ceiling = res_a.artifact.cold_start_audit.warm_item_recall_ceiling
    assert 0.0 <= ceiling <= 1.0
