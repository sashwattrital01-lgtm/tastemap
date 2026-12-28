"""Leakage-safe chronological splits, ranking metrics, bootstrap CIs, and cold-start audit."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy import sparse

from tastemap import config
from tastemap.models import (
    FittedModels,
    _normalize_rows,
    compute_intra_list_diversity,
    fit_all_models,
    fit_item_similarity_matrix,
    fit_puresvd_factors,
    parse_genres,
    rerank_candidates,
)
from tastemap.schemas import (
    ActivityBucket,
    AlgorithmName,
    BenchmarkMetricRow,
    ColdStartAudit,
    DatasetSummary,
    GenreShare,
    HyperparamSummary,
    RatingBucket,
    SensitivitySplitResult,
    SliceMetadata,
    SplitSummary,
    TradeoffPoint,
    YearCount,
)

SLICE_METADATA: tuple[SliceMetadata, ...] = (
    SliceMetadata(
        slice="all_warm",
        description="Test users with >=1 positive test event who appear in the training period.",
        definition_basis="user_seen_in_train",
    ),
    SliceMetadata(
        slice="cold_user",
        description=(
            "Test users with >=1 positive test event who have zero training events "
            "(served by popularity fallback)."
        ),
        definition_basis="user_unseen_in_train",
    ),
    SliceMetadata(
        slice="light_user",
        description="Lowest tertile of warm eval users ranked by training rating count.",
        definition_basis="train_user_activity_tertile_1",
    ),
    SliceMetadata(
        slice="medium_user",
        description="Middle tertile of warm eval users ranked by training rating count.",
        definition_basis="train_user_activity_tertile_2",
    ),
    SliceMetadata(
        slice="heavy_user",
        description="Highest tertile of warm eval users ranked by training rating count.",
        definition_basis="train_user_activity_tertile_3",
    ),
    SliceMetadata(
        slice="head_item_targets",
        description=(
            "Warm eval users with >=1 head-tier positive test target "
            "(head = top 50% cumulative positive train events)."
        ),
        definition_basis="train_item_popularity_tier_head",
    ),
    SliceMetadata(
        slice="mid_item_targets",
        description=(
            "Warm eval users with >=1 mid-tier positive test target "
            "(mid = 50-80% cumulative positive train events)."
        ),
        definition_basis="train_item_popularity_tier_mid",
    ),
    SliceMetadata(
        slice="tail_item_targets",
        description=(
            "Warm eval users with >=1 tail-tier positive test target "
            "(tail = >80% cumulative positive train events)."
        ),
        definition_basis="train_item_popularity_tier_tail",
    ),
)

ITEM_SIM_SHRINK_GRID: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 50.0)
SVD_FACTOR_GRID: tuple[int, ...] = (16, 32, 64, 128)


def _ts_to_iso(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_gini(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=np.float64))
    arr = arr[arr >= 0]
    total = float(arr.sum())
    n = len(arr)
    if n == 0 or total <= 0.0:
        return 0.0
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * total) - (n + 1.0) / n)


def compute_dataset_summary(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    *,
    dataset_name: str = config.DATASET_NAME,
    source_generated_on: str = config.DATASET_GENERATED_ON,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
) -> DatasetSummary:
    """Compute strictly aggregate dataset statistics (zero source records)."""
    n_ratings = len(ratings_df)
    n_movies_catalog = len(movies_df)
    n_movies_rated = int(ratings_df["movieId"].nunique())
    n_users = int(ratings_df["userId"].nunique())
    vals = ratings_df["rating"].to_numpy(dtype=np.float64)
    n_pos = int(np.sum(vals >= relevance_threshold))

    item_counts = ratings_df.groupby("movieId").size().to_numpy(dtype=np.int64)
    gini = _compute_gini(item_counts)
    sorted_counts = np.sort(item_counts)[::-1]
    top_n = max(1, int(np.ceil(0.10 * len(sorted_counts))))
    top_10_share = float(sorted_counts[:top_n].sum() / max(n_ratings, 1))

    rating_hist = [
        RatingBucket(rating=float(r), count=int(c))
        for r, c in ratings_df["rating"].value_counts().sort_index().items()
    ]

    user_counts = ratings_df.groupby("userId").size().to_numpy(dtype=np.int64)
    bucket_defs: list[tuple[str, int, int | None]] = [
        ("<20", 1, 19),
        ("20-49", 20, 49),
        ("50-99", 50, 99),
        ("100-249", 100, 249),
        ("250-499", 250, 499),
        ("500+", 500, None),
    ]
    activity_buckets: list[ActivityBucket] = []
    for label, lo, hi in bucket_defs:
        mask = user_counts >= lo if hi is None else (user_counts >= lo) & (user_counts <= hi)
        cnt = int(np.sum(mask))
        if label == "<20" and cnt == 0:
            continue
        activity_buckets.append(
            ActivityBucket(
                label=label,
                min_events=lo,
                max_events=hi,
                n_users=cnt,
                share_users=round(cnt / max(n_users, 1), 6),
            )
        )

    years = pd.to_datetime(ratings_df["timestamp"], unit="s", utc=True).dt.year
    yearly_ratings = [
        YearCount(year=int(y), n_ratings=int(c))
        for y, c in years.value_counts().sort_index().items()
    ]

    # Genre shares by movie catalog count and rating event count (multi-label so shares sum >= 1).
    movie_rating_map = ratings_df.groupby("movieId").size().to_dict()
    genre_movies: dict[str, int] = {}
    genre_ratings: dict[str, int] = {}
    for mid, raw_g in zip(
        movies_df["movieId"].to_numpy(), movies_df["genres"].astype(str), strict=True
    ):
        g_list = parse_genres(raw_g)
        labels = g_list if g_list else ("(no genres listed)",)
        r_cnt = int(movie_rating_map.get(int(mid), 0))
        for g in labels:
            genre_movies[g] = genre_movies.get(g, 0) + 1
            genre_ratings[g] = genre_ratings.get(g, 0) + r_cnt

    genre_shares = [
        GenreShare(
            genre=g,
            n_movies=genre_movies[g],
            n_ratings=genre_ratings[g],
            share_ratings=round(genre_ratings[g] / max(n_ratings, 1), 6),
        )
        for g in sorted(genre_movies, key=lambda name: (-genre_ratings[name], name))
    ]

    sparsity = 1.0 - (n_ratings / max(n_users * n_movies_catalog, 1))
    min_ts = int(ratings_df["timestamp"].min())
    max_ts = int(ratings_df["timestamp"].max())

    return DatasetSummary(
        dataset_name=dataset_name,
        source_generated_on=source_generated_on,
        n_ratings=n_ratings,
        n_movies_catalog=n_movies_catalog,
        n_movies_rated=n_movies_rated,
        n_users=n_users,
        n_positive_ratings=n_pos,
        positive_rate=round(n_pos / max(n_ratings, 1), 6),
        rating_mean=round(float(np.mean(vals)), 6),
        rating_std=round(float(np.std(vals, ddof=0)), 6),
        min_date_utc=_ts_to_iso(min_ts),
        max_date_utc=_ts_to_iso(max_ts),
        sparsity=round(float(sparsity), 6),
        item_popularity_gini=round(gini, 6),
        top_10pct_item_rating_share=round(top_10_share, 6),
        rating_histogram=rating_hist,
        user_activity_buckets=activity_buckets,
        yearly_ratings=yearly_ratings,
        genre_shares=genre_shares,
    )


def split_global_chronological_strict(
    ratings_df: pd.DataFrame,
    *,
    train_fraction: float = config.DEFAULT_TRAIN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split ratings into train (ts <= cutoff) and test (ts > cutoff) with zero overlap."""
    if not (0.1 <= train_fraction <= 0.95):
        raise ValueError(f"train_fraction must lie in [0.1, 0.95], got {train_fraction}")
    ts_sorted = np.sort(ratings_df["timestamp"].to_numpy(dtype=np.int64))
    if len(ts_sorted) < 2:
        raise ValueError("Cannot split fewer than 2 rating events")
    target_idx = max(0, min(len(ts_sorted) - 2, int(np.floor(len(ts_sorted) * train_fraction)) - 1))
    cutoff = int(ts_sorted[target_idx])

    train_df = ratings_df[ratings_df["timestamp"] <= cutoff].copy()
    test_df = ratings_df[ratings_df["timestamp"] > cutoff].copy()

    # Handle edge case where all tail timestamps tie with cutoff.
    if test_df.empty:
        earlier = ts_sorted[ts_sorted < cutoff]
        if len(earlier) == 0:
            raise ValueError("Cannot form strict chronological split: all timestamps are identical")
        cutoff = int(earlier[-1])
        train_df = ratings_df[ratings_df["timestamp"] <= cutoff].copy()
        test_df = ratings_df[ratings_df["timestamp"] > cutoff].copy()

    if int(train_df["timestamp"].max()) >= int(test_df["timestamp"].min()):
        raise AssertionError("Strict chronological separation violated")

    return train_df, test_df, cutoff


def split_per_user_chronological(
    ratings_df: pd.DataFrame,
    *,
    train_fraction: float = config.DEFAULT_TRAIN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Secondary diagnostic: hold out the latest (1 - frac) events within each user timeline."""
    ordered = ratings_df.sort_values(["userId", "timestamp", "movieId"], kind="stable").reset_index(
        drop=True
    )
    grp = ordered.groupby("userId", sort=False)
    pos_in_user = grp.cumcount()
    user_size = grp["userId"].transform("size")
    train_cut = np.floor(user_size * train_fraction).astype(np.int64)
    train_mask = pos_in_user < train_cut
    return ordered[train_mask].copy(), ordered[~train_mask].copy()


@dataclass(frozen=True)
class PreparedSplit:
    """Train-indexed sparse matrices and ground-truth test evaluation maps."""

    n_train_users: int
    n_train_items: int
    u2i: dict[int, int]
    m2i: dict[int, int]
    r_pos: sparse.csr_matrix
    rating_counts: np.ndarray
    genres_list: list[tuple[str, ...]]
    train_seen_by_u: dict[int, np.ndarray]
    train_pos_by_u: dict[int, np.ndarray]
    train_event_counts_by_u: dict[int, int]
    warm_test_pos: dict[int, set[int]]
    cold_test_pos: dict[int, set[int]]
    cold_test_item_count: int
    total_test_items: int
    cold_item_test_positive_events: int
    total_test_positive_events: int
    cold_user_test_positive_events: int


def prepare_split(
    movies_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
) -> PreparedSplit:
    """Build train-only indices/matrices and keep unseen test items in recall denominators."""
    train_users = np.sort(train_df["userId"].unique())
    train_items = np.sort(train_df["movieId"].unique())
    u2i = {int(u): i for i, u in enumerate(train_users)}
    m2i = {int(m): i for i, m in enumerate(train_items)}
    n_u, n_i = len(u2i), len(m2i)

    movie_genre_map = {
        int(mid): parse_genres(str(g))
        for mid, g in zip(
            movies_df["movieId"].to_numpy(), movies_df["genres"].astype(str), strict=True
        )
    }
    genres_list = [movie_genre_map.get(int(mid), ()) for mid in train_items]

    rating_counts = np.zeros(n_i, dtype=np.int32)
    for mid, cnt in train_df.groupby("movieId").size().items():
        idx = m2i.get(int(mid))
        if idx is not None:
            rating_counts[idx] = int(cnt)

    tr_pos = train_df[train_df["rating"] >= relevance_threshold]
    rows = tr_pos["userId"].map(u2i).to_numpy(dtype=np.int32)
    cols = tr_pos["movieId"].map(m2i).to_numpy(dtype=np.int32)
    data = np.ones(len(tr_pos), dtype=np.float32)
    r_pos = sparse.csr_matrix((data, (rows, cols)), shape=(n_u, n_i))

    train_seen_by_u: dict[int, np.ndarray] = {}
    train_event_counts_by_u: dict[int, int] = {}
    for uid, grp in train_df.groupby("userId", sort=False):
        u_idx = u2i[int(uid)]
        arr = np.array([m2i[int(m)] for m in grp["movieId"].to_numpy()], dtype=np.int32)
        train_seen_by_u[u_idx] = arr
        train_event_counts_by_u[u_idx] = len(arr)

    train_pos_by_u: dict[int, np.ndarray] = {
        u_idx: r_pos.indices[r_pos.indptr[u_idx] : r_pos.indptr[u_idx + 1]].astype(
            np.int32, copy=False
        )
        for u_idx in range(n_u)
    }

    te_pos = test_df[test_df["rating"] >= relevance_threshold]
    warm_test_pos: dict[int, set[int]] = {}
    cold_test_pos: dict[int, set[int]] = {}
    cold_user_pos_events = 0
    cold_item_pos_events = 0
    next_cold_id = -1

    for uid, grp in te_pos.groupby("userId", sort=True):
        mids = grp["movieId"].to_numpy()
        rel_set: set[int] = set()
        for m in mids:
            mi = int(m)
            if mi in m2i:
                rel_set.add(m2i[mi])
            else:
                rel_set.add(next_cold_id)
                next_cold_id -= 1
                cold_item_pos_events += 1
        uid_i = int(uid)
        if uid_i in u2i:
            warm_test_pos[u2i[uid_i]] = rel_set
        else:
            cold_test_pos[uid_i] = rel_set
            cold_user_pos_events += len(rel_set)

    test_item_set = set(int(m) for m in test_df["movieId"].unique())
    cold_test_items = test_item_set - set(m2i)

    return PreparedSplit(
        n_train_users=n_u,
        n_train_items=n_i,
        u2i=u2i,
        m2i=m2i,
        r_pos=r_pos,
        rating_counts=rating_counts,
        genres_list=genres_list,
        train_seen_by_u=train_seen_by_u,
        train_pos_by_u=train_pos_by_u,
        train_event_counts_by_u=train_event_counts_by_u,
        warm_test_pos=warm_test_pos,
        cold_test_pos=cold_test_pos,
        cold_test_item_count=len(cold_test_items),
        total_test_items=len(test_item_set),
        cold_item_test_positive_events=cold_item_pos_events,
        total_test_positive_events=len(te_pos),
        cold_user_test_positive_events=cold_user_pos_events,
    )


def _bootstrap_ci(
    values: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    if len(values) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(values))
    if len(values) == 1 or n_bootstrap <= 0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_bootstrap, len(values)))
    means = values[indices].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def _compute_ranking_for_user(
    top_indices: np.ndarray,
    relevant: set[int],
    k: int,
) -> tuple[float, float, float, float]:
    """Return (recall@k, ndcg@k, hit_rate@k, precision@k) for one user."""
    if not relevant or k <= 0:
        return 0.0, 0.0, 0.0, 0.0
    hits = np.fromiter(
        (1.0 if int(idx) in relevant else 0.0 for idx in top_indices[:k]),
        dtype=np.float64,
        count=min(k, len(top_indices)),
    )
    hit_sum = float(hits.sum())
    recall = hit_sum / float(len(relevant))
    hit_rate = 1.0 if hit_sum > 0.0 else 0.0
    precision = hit_sum / float(k)
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2, dtype=np.float64))
    dcg = float(np.dot(hits, discounts))
    ideal_len = min(len(relevant), k)
    idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2, dtype=np.float64))))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0
    return recall, ndcg, hit_rate, precision


def _evaluate_users_at_ks(
    models: FittedModels,
    split: PreparedSplit,
    *,
    algorithm: AlgorithmName,
    slice_name: str,
    user_targets: list[tuple[int | None, set[int]]],
    k_values: tuple[int, ...],
    n_bootstrap: int,
    seed: int,
    novelty: float = 0.0,
    diversity: float = 0.0,
) -> list[BenchmarkMetricRow]:
    """Evaluate one algorithm on a list of (train_user_idx_or_None, relevant_set) pairs."""
    n_users = len(user_targets)
    if n_users == 0:
        return [
            BenchmarkMetricRow(
                algorithm=algorithm,
                slice=slice_name,
                k=k,
                n_users=0,
                recall_at_k=0.0,
                recall_ci_low=0.0,
                recall_ci_high=0.0,
                ndcg_at_k=0.0,
                ndcg_ci_low=0.0,
                ndcg_ci_high=0.0,
                hit_rate_at_k=0.0,
                precision_at_k=0.0,
                catalog_coverage_at_k=0.0,
                novelty_at_k_bits=0.0,
                diversity_at_k=0.0,
                fallback_rate=0.0,
                head_rec_share=0.0,
                mid_rec_share=0.0,
                tail_rec_share=0.0,
            )
            for k in k_values
        ]

    max_k = max(k_values)
    per_u_recall: dict[int, list[float]] = {k: [] for k in k_values}
    per_u_ndcg: dict[int, list[float]] = {k: [] for k in k_values}
    per_u_hit: dict[int, list[float]] = {k: [] for k in k_values}
    per_u_prec: dict[int, list[float]] = {k: [] for k in k_values}
    per_u_nov: dict[int, list[float]] = {k: [] for k in k_values}
    per_u_div: dict[int, list[float]] = {k: [] for k in k_values}
    unique_recs: dict[int, set[int]] = {k: set() for k in k_values}
    tier_slots: dict[int, dict[int, int]] = {k: {1: 0, 2: 0, 3: 0, 0: 0} for k in k_values}
    total_slots: dict[int, int] = {k: 0 for k in k_values}
    fallback_count = 0

    for u_idx, rel_set in user_targets:
        if u_idx is None:
            raw_scores = models.popularity_scores
            used_fallback = True
            excluded: np.ndarray | None = None
        else:
            pos_idx = split.train_pos_by_u.get(u_idx, np.empty(0, dtype=np.int32))
            raw_scores, used_fallback = models.score_profile(algorithm, pos_idx)
            excluded = split.train_seen_by_u.get(u_idx)
        if used_fallback:
            fallback_count += 1

        reranked = rerank_candidates(
            raw_scores,
            excluded_indices=excluded,
            k=max_k,
            novelty=novelty,
            diversity=diversity,
            novelty_bits=models.novelty_bits,
            novelty_norm=models.novelty_norm,
            genre_matrix=models.genre_matrix,
            tie_break_counts=models.rating_counts,
        )
        top_arr = np.array([item.item_idx for item in reranked], dtype=np.int32)

        for k in k_values:
            sub = top_arr[:k]
            r, n, hr, pr = _compute_ranking_for_user(sub, rel_set, k)
            per_u_recall[k].append(r)
            per_u_ndcg[k].append(n)
            per_u_hit[k].append(hr)
            per_u_prec[k].append(pr)
            if len(sub) > 0:
                per_u_nov[k].append(float(np.mean(models.novelty_bits[sub])))
                per_u_div[k].append(compute_intra_list_diversity(sub, models.genre_matrix))
                unique_recs[k].update(int(x) for x in sub)
                for x in sub:
                    tier_slots[k][int(models.tier_codes[int(x)])] += 1
                total_slots[k] += len(sub)
            else:
                per_u_nov[k].append(0.0)
                per_u_div[k].append(0.0)

    denom_items = max(split.n_train_items, 1)
    fallback_rate = fallback_count / float(n_users)
    rows: list[BenchmarkMetricRow] = []
    for k in k_values:
        # Derive deterministic seed per (algorithm, slice, k).
        offset = sum(ord(c) for c in f"{algorithm}:{slice_name}:{k}")
        r_mean, r_lo, r_hi = _bootstrap_ci(
            np.array(per_u_recall[k], dtype=np.float64),
            n_bootstrap=n_bootstrap,
            seed=seed + offset,
        )
        n_mean, n_lo, n_hi = _bootstrap_ci(
            np.array(per_u_ndcg[k], dtype=np.float64),
            n_bootstrap=n_bootstrap,
            seed=seed + offset + 10_000,
        )
        denom_slots = max(total_slots[k], 1)
        rows.append(
            BenchmarkMetricRow(
                algorithm=algorithm,
                slice=slice_name,
                k=k,
                n_users=n_users,
                recall_at_k=round(r_mean, 6),
                recall_ci_low=round(r_lo, 6),
                recall_ci_high=round(r_hi, 6),
                ndcg_at_k=round(n_mean, 6),
                ndcg_ci_low=round(n_lo, 6),
                ndcg_ci_high=round(n_hi, 6),
                hit_rate_at_k=round(float(np.mean(per_u_hit[k])), 6),
                precision_at_k=round(float(np.mean(per_u_prec[k])), 6),
                catalog_coverage_at_k=round(len(unique_recs[k]) / float(denom_items), 6),
                novelty_at_k_bits=round(float(np.mean(per_u_nov[k])), 6),
                diversity_at_k=round(float(np.mean(per_u_div[k])), 6),
                fallback_rate=round(fallback_rate, 6),
                head_rec_share=round(tier_slots[k][1] / float(denom_slots), 6),
                mid_rec_share=round(tier_slots[k][2] / float(denom_slots), 6),
                tail_rec_share=round(tier_slots[k][3] / float(denom_slots), 6),
            )
        )
    return rows


def build_slice_targets(
    split: PreparedSplit,
    tier_codes: np.ndarray,
    *,
    include_cold_users: bool = True,
) -> dict[str, list[tuple[int | None, set[int]]]]:
    """Construct user target lists for all slices using strictly train-derived definitions."""
    warm_users = sorted(split.warm_test_pos)
    slices: dict[str, list[tuple[int | None, set[int]]]] = {
        "all_warm": [(u, split.warm_test_pos[u]) for u in warm_users],
    }
    if include_cold_users:
        slices["cold_user"] = [(None, split.cold_test_pos[u]) for u in sorted(split.cold_test_pos)]

    # Activity tertiles strictly from train event counts.
    ranked_warm = sorted(warm_users, key=lambda u: (split.train_event_counts_by_u.get(u, 0), u))
    n_w = len(ranked_warm)
    t1 = n_w // 3
    t2 = (2 * n_w) // 3
    slices["light_user"] = [(u, split.warm_test_pos[u]) for u in ranked_warm[:t1]]
    slices["medium_user"] = [(u, split.warm_test_pos[u]) for u in ranked_warm[t1:t2]]
    slices["heavy_user"] = [(u, split.warm_test_pos[u]) for u in ranked_warm[t2:]]

    # Item-tier target slices strictly from train popularity tier codes.
    for slice_name, tier_code in (
        ("head_item_targets", 1),
        ("mid_item_targets", 2),
        ("tail_item_targets", 3),
    ):
        entries: list[tuple[int | None, set[int]]] = []
        for u in warm_users:
            rel_tier = {
                item_idx
                for item_idx in split.warm_test_pos[u]
                if item_idx >= 0 and int(tier_codes[item_idx]) == tier_code
            }
            if rel_tier:
                entries.append((u, rel_tier))
        slices[slice_name] = entries

    return slices


def tune_hyperparameters_chronological(
    movies_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    val_fraction: float = config.DEFAULT_VAL_FRACTION_WITHIN_TRAIN,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
    seed: int = config.DEFAULT_SEED,
) -> tuple[float, int, list[HyperparamSummary]]:
    """Tune ItemKNN shrinkage and PureSVD factors on an inner chronological train split."""
    sub_train, val_df, _ = split_global_chronological_strict(
        train_df, train_fraction=1.0 - val_fraction
    )
    val_split = prepare_split(movies_df, sub_train, val_df, relevance_threshold=relevance_threshold)
    warm_targets = [(u, val_split.warm_test_pos[u]) for u in sorted(val_split.warm_test_pos)]

    if not warm_targets:
        return (
            10.0,
            32,
            [
                HyperparamSummary(
                    algorithm="popularity",
                    method="inner_chronological_validation",
                    validation_ndcg_at_10=0.0,
                    validation_recall_at_10=0.0,
                    selected_params={"scoring": "train_positive_count"},
                ),
                HyperparamSummary(
                    algorithm="item_similarity",
                    method="inner_chronological_validation",
                    validation_ndcg_at_10=0.0,
                    validation_recall_at_10=0.0,
                    selected_params={
                        "shrink": 10.0,
                        "max_neighbors": config.ITEM_SIM_MAX_NEIGHBORS,
                    },
                ),
                HyperparamSummary(
                    algorithm="factorization",
                    method="inner_chronological_validation",
                    validation_ndcg_at_10=0.0,
                    validation_recall_at_10=0.0,
                    selected_params={"n_factors": 32},
                ),
            ],
        )

    base_models = fit_all_models(
        val_split.r_pos,
        val_split.rating_counts,
        val_split.genres_list,
        item_sim_shrink=10.0,
        svd_factors=32,
        seed=seed,
    )

    def _quick_score(m: FittedModels, algo: AlgorithmName) -> tuple[float, float]:
        rows = _evaluate_users_at_ks(
            m,
            val_split,
            algorithm=algo,
            slice_name="validation",
            user_targets=warm_targets,
            k_values=(10,),
            n_bootstrap=0,
            seed=seed,
        )
        return rows[0].ndcg_at_k, rows[0].recall_at_k

    pop_ndcg, pop_recall = _quick_score(base_models, "popularity")

    best_shrink = 10.0
    best_knn_key = (-1.0, -1.0, -10.0)
    best_knn_metrics = (0.0, 0.0)
    for shrink in ITEM_SIM_SHRINK_GRID:
        sim = fit_item_similarity_matrix(val_split.r_pos, shrink=shrink)
        cand = FittedModels(
            popularity_scores=base_models.popularity_scores,
            item_sim=sim,
            item_factors=base_models.item_factors,
            singular_values=base_models.singular_values,
            item_factors_norm=base_models.item_factors_norm,
            pos_counts=base_models.pos_counts,
            rating_counts=base_models.rating_counts,
            novelty_bits=base_models.novelty_bits,
            novelty_norm=base_models.novelty_norm,
            tier_codes=base_models.tier_codes,
            genre_matrix=base_models.genre_matrix,
            genre_vocab=base_models.genre_vocab,
            item_sim_shrink=shrink,
            svd_factors=base_models.svd_factors,
        )
        ndcg, recall = _quick_score(cand, "item_similarity")
        key = (ndcg, recall, shrink)
        if key > best_knn_key:
            best_knn_key = key
            best_shrink = shrink
            best_knn_metrics = (ndcg, recall)

    max_rank = max(1, min(val_split.r_pos.shape) - 1)
    factor_candidates = sorted({min(f, max_rank) for f in SVD_FACTOR_GRID})
    best_factors = factor_candidates[0]
    best_svd_key = (-1.0, -1.0, -best_factors)
    best_svd_metrics = (0.0, 0.0)
    for factors in factor_candidates:
        v_mat, s_vals = fit_puresvd_factors(val_split.r_pos, n_factors=factors, seed=seed)
        cand = FittedModels(
            popularity_scores=base_models.popularity_scores,
            item_sim=base_models.item_sim,
            item_factors=v_mat,
            singular_values=s_vals,
            item_factors_norm=_normalize_rows(v_mat),
            pos_counts=base_models.pos_counts,
            rating_counts=base_models.rating_counts,
            novelty_bits=base_models.novelty_bits,
            novelty_norm=base_models.novelty_norm,
            tier_codes=base_models.tier_codes,
            genre_matrix=base_models.genre_matrix,
            genre_vocab=base_models.genre_vocab,
            item_sim_shrink=best_shrink,
            svd_factors=int(v_mat.shape[1]),
        )
        ndcg, recall = _quick_score(cand, "factorization")
        # Prefer smaller rank on exact tie for parsimony.
        key = (ndcg, recall, -factors)
        if key > best_svd_key:
            best_svd_key = key
            best_factors = int(v_mat.shape[1])
            best_svd_metrics = (ndcg, recall)

    summaries = [
        HyperparamSummary(
            algorithm="popularity",
            method="inner_chronological_validation",
            validation_ndcg_at_10=pop_ndcg,
            validation_recall_at_10=pop_recall,
            selected_params={"scoring": "train_positive_count"},
        ),
        HyperparamSummary(
            algorithm="item_similarity",
            method="inner_chronological_validation",
            validation_ndcg_at_10=best_knn_metrics[0],
            validation_recall_at_10=best_knn_metrics[1],
            selected_params={
                "shrink": float(best_shrink),
                "max_neighbors": config.ITEM_SIM_MAX_NEIGHBORS,
            },
        ),
        HyperparamSummary(
            algorithm="factorization",
            method="inner_chronological_validation",
            validation_ndcg_at_10=best_svd_metrics[0],
            validation_recall_at_10=best_svd_metrics[1],
            selected_params={"n_factors": int(best_factors), "method": "pure_svd_binary"},
        ),
    ]
    return float(best_shrink), int(best_factors), summaries


def run_tradeoff_sweep(
    models: FittedModels,
    split: PreparedSplit,
    *,
    k: int = 10,
    grid: tuple[float, ...] = config.TRADEOFF_GRID,
    seed: int = config.DEFAULT_SEED,
) -> list[TradeoffPoint]:
    """Evaluate novelty/diversity re-ranking grid on warm users with zero bootstrap overhead."""
    warm_targets = [(u, split.warm_test_pos[u]) for u in sorted(split.warm_test_pos)]
    points: list[TradeoffPoint] = []
    for algo in config.ALGORITHMS:
        for nov in grid:
            for div in grid:
                row = _evaluate_users_at_ks(
                    models,
                    split,
                    algorithm=algo,
                    slice_name="all_warm",
                    user_targets=warm_targets,
                    k_values=(k,),
                    n_bootstrap=0,
                    seed=seed,
                    novelty=nov,
                    diversity=div,
                )[0]
                points.append(
                    TradeoffPoint(
                        algorithm=algo,
                        k=k,
                        novelty_weight=nov,
                        diversity_weight=div,
                        recall_at_k=row.recall_at_k,
                        ndcg_at_k=row.ndcg_at_k,
                        catalog_coverage_at_k=row.catalog_coverage_at_k,
                        novelty_at_k_bits=row.novelty_at_k_bits,
                        diversity_at_k=row.diversity_at_k,
                        head_rec_share=row.head_rec_share,
                        tail_rec_share=row.tail_rec_share,
                    )
                )
    return points


def build_split_summary_and_cold_audit(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split: PreparedSplit,
    tier_codes: np.ndarray,
    *,
    cutoff_ts: int,
    train_fraction: float,
    relevance_threshold: float,
) -> tuple[SplitSummary, ColdStartAudit]:
    train_min = int(train_df["timestamp"].min())
    train_max = int(train_df["timestamp"].max())
    test_min = int(test_df["timestamp"].min())
    test_max = int(test_df["timestamp"].max())

    n_train_pos = int((train_df["rating"] >= relevance_threshold).sum())
    n_test_pos = split.total_test_positive_events
    n_warm_eval = len(split.warm_test_pos)
    n_cold_eval = len(split.cold_test_pos)
    total_eval_users = n_warm_eval + n_cold_eval

    split_summary = SplitSummary(
        method="global_chronological_strict",
        train_fraction_target=train_fraction,
        cutoff_timestamp_utc=_ts_to_iso(cutoff_ts),
        train_min_date_utc=_ts_to_iso(train_min),
        train_max_date_utc=_ts_to_iso(train_max),
        test_min_date_utc=_ts_to_iso(test_min),
        test_max_date_utc=_ts_to_iso(test_max),
        strict_time_separation=(train_max < test_min),
        n_train_events=len(train_df),
        n_test_events=len(test_df),
        n_train_positives=n_train_pos,
        n_test_positives=n_test_pos,
        n_train_users=split.n_train_users,
        n_test_users=int(test_df["userId"].nunique()),
        n_warm_eval_users=n_warm_eval,
        n_cold_eval_users=n_cold_eval,
        n_train_items=split.n_train_items,
        n_test_items=split.total_test_items,
        n_cold_test_items=split.cold_test_item_count,
        n_head_items=int(np.sum(tier_codes == 1)),
        n_mid_items=int(np.sum(tier_codes == 2)),
        n_tail_items=int(np.sum(tier_codes == 3)),
        head_max_rank_share=config.HEAD_MAX_RANK_SHARE,
        mid_max_rank_share=config.MID_MAX_RANK_SHARE,
    )

    cold_item_pos_share = split.cold_item_test_positive_events / max(n_test_pos, 1)
    cold_audit = ColdStartAudit(
        cold_user_count=n_cold_eval,
        total_test_eval_users=total_eval_users,
        cold_user_share=round(n_cold_eval / max(total_eval_users, 1), 6),
        cold_user_positive_event_share=round(
            split.cold_user_test_positive_events / max(n_test_pos, 1), 6
        ),
        cold_item_count=split.cold_test_item_count,
        total_test_items=split.total_test_items,
        cold_item_share=round(split.cold_test_item_count / max(split.total_test_items, 1), 6),
        cold_item_test_positive_share=round(cold_item_pos_share, 6),
        warm_item_recall_ceiling=round(1.0 - cold_item_pos_share, 6),
        note=(
            "Under the strict global chronological holdout, most MovieLens users finish rating "
            "inside a short window (median span ~78 minutes), leaving a small warm cohort and a "
            "large cold-user cohort. Unseen test items remain in Recall/NDCG denominators, so no "
            "train-only collaborative model can exceed warm_item_recall_ceiling."
        ),
    )
    return split_summary, cold_audit


def run_per_user_sensitivity_split(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    *,
    item_sim_shrink: float,
    svd_factors: int,
    train_fraction: float = config.DEFAULT_TRAIN_FRACTION,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
    k_values: tuple[int, ...] = config.DEFAULT_K_VALUES,
    n_bootstrap: int = config.DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = config.DEFAULT_SEED,
) -> SensitivitySplitResult:
    """Evaluate the same tuned model specs on a per-user chronological 80/20 split."""
    tr_u, te_u = split_per_user_chronological(ratings_df, train_fraction=train_fraction)
    prep = prepare_split(movies_df, tr_u, te_u, relevance_threshold=relevance_threshold)
    models = fit_all_models(
        prep.r_pos,
        prep.rating_counts,
        prep.genres_list,
        item_sim_shrink=item_sim_shrink,
        svd_factors=svd_factors,
        seed=seed,
    )
    slices = build_slice_targets(prep, models.tier_codes, include_cold_users=True)
    results: list[BenchmarkMetricRow] = []
    for algo in config.ALGORITHMS:
        for slice_name in config.PRIMARY_SLICES:
            results.extend(
                _evaluate_users_at_ks(
                    models,
                    prep,
                    algorithm=algo,
                    slice_name=slice_name,
                    user_targets=slices.get(slice_name, []),
                    k_values=k_values,
                    n_bootstrap=n_bootstrap,
                    seed=seed + 50_000,
                )
            )

    holdout_pct = round((1.0 - train_fraction) * 100)
    cold_share = prep.cold_item_test_positive_events / max(prep.total_test_positive_events, 1)
    return SensitivitySplitResult(
        split="per_user_chronological",
        description=(
            f"Supplementary sensitivity check holding out the latest {holdout_pct}% of each "
            "user's timeline. Not globally time-separated across users (do not treat as a "
            "deployment forecast), but provides a larger warm cohort to compare algorithm "
            "families with tighter CIs."
        ),
        global_time_separated=False,
        train_fraction_per_user=train_fraction,
        n_train_events=len(tr_u),
        n_test_events=len(te_u),
        n_train_items=prep.n_train_items,
        n_warm_eval_users=len(prep.warm_test_pos),
        n_cold_test_items=prep.cold_test_item_count,
        cold_item_test_positive_share=round(cold_share, 6),
        warm_item_recall_ceiling=round(1.0 - cold_share, 6),
        results=results,
    )
