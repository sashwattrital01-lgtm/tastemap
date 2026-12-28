"""Consistent recommender models, MMR novelty/diversity re-ranking, and local bundle I/O."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

from tastemap import config
from tastemap.bootstrap import DataIntegrityError, DatasetUnavailableError, compute_file_hashes
from tastemap.schemas import (
    AlgorithmName,
    MovieCatalogItem,
    PopularityTier,
    RecommendedMovie,
    RecommendResponse,
    SeedMatchEvidence,
    SlateSummary,
)

MODEL_MANIFEST_FILENAME = "manifest.json"
MODEL_METADATA_FILENAME = "metadata.json"
MODEL_CATALOG_FILENAME = "catalog.json"
MODEL_ARRAYS_FILENAME = "arrays.npz"
MODEL_BUNDLE_SCHEMA_VERSION = "1.0.0"

_YEAR_SUFFIX_RE = re.compile(r"\((\d{4})\)\s*$")
NO_GENRE_LABEL = "(no genres listed)"


def parse_title_year(title: str) -> int | None:
    """Extract release year suffix from MovieLens title format, if present."""
    match = _YEAR_SUFFIX_RE.search(title.strip())
    if not match:
        return None
    year = int(match.group(1))
    return year if 1870 <= year <= 2035 else None


def parse_genres(raw_genres: str) -> tuple[str, ...]:
    """Parse pipe-separated MovieLens genres, excluding the empty sentinel."""
    if not raw_genres or raw_genres.strip() == NO_GENRE_LABEL:
        return ()
    parts = [g.strip() for g in raw_genres.split("|") if g.strip() and g.strip() != NO_GENRE_LABEL]
    # Preserve sorted unique order for deterministic output and hashing.
    return tuple(sorted(set(parts)))


def encode_genre_matrix(
    genres_list: list[tuple[str, ...]],
    genre_vocab: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return binary (n_items, n_genres) uint8 matrix and ordered genre vocabulary."""
    vocab = sorted({g for row in genres_list for g in row}) if genre_vocab is None else genre_vocab
    g2i = {g: idx for idx, g in enumerate(vocab)}
    mat = np.zeros((len(genres_list), len(vocab)), dtype=np.float32)
    for row_idx, row in enumerate(genres_list):
        for g in row:
            col = g2i.get(g)
            if col is not None:
                mat[row_idx, col] = 1.0
    return mat, vocab


def compute_genre_jaccard_row(
    item_idx: int,
    other_indices: np.ndarray,
    genre_matrix: np.ndarray,
) -> np.ndarray:
    """Vectorized genre Jaccard similarity between one item and an array of items."""
    if len(other_indices) == 0 or genre_matrix.shape[1] == 0:
        return np.zeros(len(other_indices), dtype=np.float64)
    vec = genre_matrix[item_idx]
    others = genre_matrix[other_indices]
    inter = others @ vec
    union = others.sum(axis=1) + vec.sum() - inter
    return np.divide(
        inter, union, out=np.zeros(len(other_indices), dtype=np.float64), where=union > 0
    )


def compute_intra_list_diversity(indices: np.ndarray, genre_matrix: np.ndarray) -> float:
    """Mean pairwise genre Jaccard distance (1 - J) within a recommendation slate."""
    n = len(indices)
    if n < 2:
        return 0.0
    if genre_matrix.shape[1] == 0:
        return 1.0
    sub = genre_matrix[indices]
    inter = sub @ sub.T
    norms = sub.sum(axis=1)
    union = norms[:, None] + norms[None, :] - inter
    sim = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)
    tri_u = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - sim[tri_u]))


def compute_novelty_bits(pos_counts: np.ndarray, n_users: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Laplace-smoothed self-information novelty (-log2 p(i)) and normalized [0, 1]."""
    denom = max(float(n_users) + 2.0, 2.0)
    probs = (pos_counts.astype(np.float64) + 1.0) / denom
    bits = -np.log2(np.clip(probs, 1e-12, 1.0))
    b_min = float(np.min(bits)) if len(bits) else 0.0
    b_max = float(np.max(bits)) if len(bits) else 0.0
    norm = np.zeros_like(bits) if b_max - b_min <= 1e-12 else (bits - b_min) / (b_max - b_min)
    return bits, norm


def compute_popularity_tiers(
    pos_counts: np.ndarray,
    *,
    head_max_share: float = config.HEAD_MAX_RANK_SHARE,
    mid_max_share: float = config.MID_MAX_RANK_SHARE,
) -> tuple[np.ndarray, dict[str, int]]:
    """Assign each item index to head/mid/tail/cold by cumulative positive interactions."""
    n_items = len(pos_counts)
    # Integer codes: 0=cold, 1=head, 2=mid, 3=tail
    tiers = np.zeros(n_items, dtype=np.int8)
    positive_idx = np.flatnonzero(pos_counts > 0)
    if len(positive_idx) == 0:
        return tiers, {"head": 0, "mid": 0, "tail": 0, "cold": n_items}

    # Deterministic sort: count desc, then index asc.
    order = np.lexsort((positive_idx, -pos_counts[positive_idx]))
    sorted_idx = positive_idx[order]
    sorted_counts = pos_counts[sorted_idx].astype(np.float64)
    total = float(sorted_counts.sum())
    cum_share = np.cumsum(sorted_counts) / total

    for pos, idx in enumerate(sorted_idx):
        share = cum_share[pos]
        if share <= head_max_share:
            tiers[idx] = 1  # head
        elif share <= mid_max_share:
            tiers[idx] = 2  # mid
        else:
            tiers[idx] = 3  # tail

    # Ensure at least 1 head item if positives exist.
    if not np.any(tiers == 1):
        tiers[sorted_idx[0]] = 1

    counts = {
        "head": int(np.sum(tiers == 1)),
        "mid": int(np.sum(tiers == 2)),
        "tail": int(np.sum(tiers == 3)),
        "cold": int(np.sum(tiers == 0)),
    }
    return tiers, counts


TIER_CODE_TO_NAME: dict[int, PopularityTier] = {
    0: "cold",
    1: "head",
    2: "mid",
    3: "tail",
}


@dataclass(frozen=True)
class RerankedItem:
    """One ranked candidate with transparent component scores."""

    item_idx: int
    base_score: float
    novelty_bits: float
    novelty_score: float
    diversity_penalty: float
    final_score: float


def rerank_candidates(
    raw_scores: np.ndarray,
    *,
    excluded_indices: np.ndarray | None,
    k: int,
    novelty: float,
    diversity: float,
    novelty_bits: np.ndarray,
    novelty_norm: np.ndarray,
    genre_matrix: np.ndarray,
    tie_break_counts: np.ndarray,
    novelty_scale: float = config.NOVELTY_RERANK_SCALE,
    diversity_scale: float = config.DIVERSITY_RERANK_SCALE,
    pool_min: int = config.DEFAULT_CANDIDATE_POOL_MIN,
    pool_multiplier: int = config.DEFAULT_CANDIDATE_POOL_MULTIPLIER,
) -> list[RerankedItem]:
    """Select top-K items using the shared relevance + novelty + MMR genre diversity formula.

    Formula:
        w_n = novelty_scale * novelty
        w_d = diversity_scale * diversity
        diversity_penalty(i) = w_d * max_{j in selected} genre_jaccard(i, j)
        final_score(i) = (1 - w_n) * norm_base(i) + w_n * novelty_norm(i) - diversity_penalty(i)
    """
    n_items = len(raw_scores)
    if n_items == 0 or k <= 0:
        return []

    scores = np.array(raw_scores, dtype=np.float64, copy=True)
    if excluded_indices is not None and len(excluded_indices) > 0:
        scores[excluded_indices] = -np.inf

    valid_mask = np.isfinite(scores)
    valid_indices = np.flatnonzero(valid_mask)
    if len(valid_indices) == 0:
        return []

    eff_k = min(k, len(valid_indices))
    pool_size = min(len(valid_indices), max(pool_min, eff_k * pool_multiplier))

    # Deterministic ordering: raw score desc, tie_break_counts desc, item_idx asc.
    v_scores = scores[valid_indices]
    v_ties = tie_break_counts[valid_indices]
    order = np.lexsort((valid_indices, -v_ties, -v_scores))
    pool_indices = valid_indices[order[:pool_size]]
    pool_raw = scores[pool_indices]

    r_min = float(np.min(pool_raw))
    r_max = float(np.max(pool_raw))
    if r_max - r_min <= 1e-12:
        norm_base = np.ones(len(pool_indices), dtype=np.float64)
    else:
        norm_base = (pool_raw - r_min) / (r_max - r_min)

    pool_nov_bits = novelty_bits[pool_indices]
    pool_nov_norm = novelty_norm[pool_indices]

    if novelty <= 0.0 and diversity <= 0.0:
        out: list[RerankedItem] = []
        for pos in range(eff_k):
            idx = int(pool_indices[pos])
            bs = float(norm_base[pos])
            out.append(
                RerankedItem(
                    item_idx=idx,
                    base_score=bs,
                    novelty_bits=float(pool_nov_bits[pos]),
                    novelty_score=float(pool_nov_norm[pos]),
                    diversity_penalty=0.0,
                    final_score=bs,
                )
            )
        return out

    w_n = novelty_scale * float(novelty)
    w_d = diversity_scale * float(diversity)
    combined_rel = (1.0 - w_n) * norm_base + w_n * pool_nov_norm

    selected_mask = np.zeros(len(pool_indices), dtype=bool)
    max_sim_to_selected = np.zeros(len(pool_indices), dtype=np.float64)
    pool_ties = tie_break_counts[pool_indices]

    chosen: list[RerankedItem] = []
    for _ in range(eff_k):
        div_pen = w_d * max_sim_to_selected
        obj = combined_rel - div_pen
        obj[selected_mask] = -np.inf

        best_score = float(np.max(obj))
        tied = np.flatnonzero(np.abs(obj - best_score) <= 1e-12)
        if len(tied) > 1:
            tie_order = np.lexsort((pool_indices[tied], -pool_ties[tied], -norm_base[tied]))
            best_pos = int(tied[tie_order[0]])
        else:
            best_pos = int(tied[0])

        selected_mask[best_pos] = True
        picked_idx = int(pool_indices[best_pos])
        bs = float(norm_base[best_pos])
        ns = float(pool_nov_norm[best_pos])
        dp = float(div_pen[best_pos])
        fs = float((1.0 - w_n) * bs + w_n * ns - dp)
        chosen.append(
            RerankedItem(
                item_idx=picked_idx,
                base_score=bs,
                novelty_bits=float(pool_nov_bits[best_pos]),
                novelty_score=ns,
                diversity_penalty=dp,
                final_score=fs,
            )
        )

        if w_d > 0.0 and len(chosen) < eff_k:
            remaining = np.flatnonzero(~selected_mask)
            if len(remaining) > 0:
                sims = compute_genre_jaccard_row(picked_idx, pool_indices[remaining], genre_matrix)
                max_sim_to_selected[remaining] = np.maximum(max_sim_to_selected[remaining], sims)

    return chosen


def prune_csr_top_k(matrix: sparse.csr_matrix, max_neighbors: int) -> sparse.csr_matrix:
    """Keep up to max_neighbors largest positive entries per CSR row deterministically."""
    if max_neighbors <= 0:
        return sparse.csr_matrix(matrix.shape, dtype=matrix.dtype)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    indptr = matrix.indptr
    indices = matrix.indices
    data = matrix.data

    for r in range(matrix.shape[0]):
        start, end = indptr[r], indptr[r + 1]
        if start == end:
            continue
        r_idx = indices[start:end]
        r_val = data[start:end]
        pos_mask = r_val > 0
        if not np.any(pos_mask):
            continue
        r_idx = r_idx[pos_mask]
        r_val = r_val[pos_mask]
        if len(r_val) > max_neighbors:
            order = np.lexsort((r_idx, -r_val))[:max_neighbors]
            r_idx = r_idx[order]
            r_val = r_val[order]
        rows.append(np.full(len(r_idx), r, dtype=np.int32))
        cols.append(r_idx.astype(np.int32, copy=False))
        vals.append(r_val.astype(np.float32, copy=False))

    if not rows:
        return sparse.csr_matrix(matrix.shape, dtype=np.float32)
    return sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=matrix.shape,
        dtype=np.float32,
    )


def fit_popularity_scores(
    pos_counts: np.ndarray,
    rating_counts: np.ndarray,
) -> np.ndarray:
    """Deterministic popularity baseline score (positive count with tiny tie-break)."""
    return pos_counts.astype(np.float64) + 1e-6 * rating_counts.astype(np.float64)


def fit_item_similarity_matrix(
    r_pos: sparse.csr_matrix,
    *,
    shrink: float = 10.0,
    max_neighbors: int = config.ITEM_SIM_MAX_NEIGHBORS,
) -> sparse.csr_matrix:
    """Sparse shrunk cosine item-item similarity computed strictly from r_pos."""
    item_cnt = np.asarray(r_pos.sum(axis=0)).ravel().astype(np.float64)
    cooc = (r_pos.T @ r_pos).tocoo().astype(np.float64)
    # Remove diagonal (self-similarity = 0).
    off_diag = cooc.row != cooc.col
    rows = cooc.row[off_diag]
    cols = cooc.col[off_diag]
    vals = cooc.data[off_diag]
    denom = np.sqrt(item_cnt[rows] * item_cnt[cols]) + float(shrink)
    sims = np.divide(vals, denom, out=np.zeros_like(vals), where=denom > 0)
    csr = sparse.csr_matrix((sims.astype(np.float32), (rows, cols)), shape=cooc.shape)
    return prune_csr_top_k(csr, max_neighbors)


def fit_puresvd_factors(
    r_pos: sparse.csr_matrix,
    *,
    n_factors: int = 32,
    seed: int = config.DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic PureSVD item factors V (n_items, k) and singular values s (k,)."""
    n_users, n_items = r_pos.shape
    max_rank = min(n_users, n_items) - 1
    if max_rank < 1:
        return np.zeros((n_items, 1), dtype=np.float32), np.zeros(1, dtype=np.float32)

    k = min(int(n_factors), max_rank)
    if min(n_users, n_items) <= 1500:
        # Exact full SVD is fast and free of ARPACK iterative-state nondeterminism.
        _, s_full, vt_full = np.linalg.svd(r_pos.toarray().astype(np.float64), full_matrices=False)
        s_sorted = s_full[:k].astype(np.float64)
        v_mat = vt_full[:k].T.astype(np.float64)
    else:
        rng = np.random.default_rng(seed)
        v0 = rng.standard_normal(min(n_users, n_items))
        _, s_vec, vt = svds(r_pos.astype(np.float64), k=k, v0=v0, tol=1e-10)
        order = np.argsort(-s_vec, kind="stable")
        s_sorted = s_vec[order].astype(np.float64)
        v_mat = vt[order].T.astype(np.float64)

    # Canonicalize sign per component for cross-platform bit determinism.
    for col in range(v_mat.shape[1]):
        pivot = int(np.argmax(np.abs(v_mat[:, col])))
        if v_mat[pivot, col] < 0:
            v_mat[:, col] *= -1.0

    return v_mat.astype(np.float32), s_sorted.astype(np.float32)


@dataclass(frozen=True)
class FittedModels:
    """In-memory fitted representations for all three algorithms sharing one item index."""

    popularity_scores: np.ndarray  # (n_items,)
    item_sim: sparse.csr_matrix  # (n_items, n_items)
    item_factors: np.ndarray  # (n_items, n_factors)
    singular_values: np.ndarray  # (n_factors,)
    item_factors_norm: np.ndarray  # L2-normalized rows for seed-evidence cosine similarity
    pos_counts: np.ndarray  # (n_items,)
    rating_counts: np.ndarray  # (n_items,)
    novelty_bits: np.ndarray  # (n_items,)
    novelty_norm: np.ndarray  # (n_items,)
    tier_codes: np.ndarray  # (n_items,) int8: 0=cold, 1=head, 2=mid, 3=tail
    genre_matrix: np.ndarray  # (n_items, n_genres) float32
    genre_vocab: list[str]
    item_sim_shrink: float
    svd_factors: int

    def score_profile(
        self,
        algorithm: AlgorithmName,
        positive_indices: np.ndarray,
        positive_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Compute raw item scores for a user history or seed set.

        Returns (raw_scores, used_popularity_fallback).
        """
        if algorithm == "popularity" or len(positive_indices) == 0:
            return self.popularity_scores, True

        weights = (
            np.ones(len(positive_indices), dtype=np.float32)
            if positive_weights is None
            else positive_weights.astype(np.float32, copy=False)
        )
        if algorithm == "item_similarity":
            vec = weights @ self.item_sim[positive_indices]
            raw = np.asarray(vec, dtype=np.float64).ravel()
            if float(np.max(raw)) <= 0.0:
                return self.popularity_scores, True
            return raw, False

        if algorithm == "factorization":
            profile = weights @ self.item_factors[positive_indices]
            raw = (self.item_factors @ profile).astype(np.float64)
            if not np.any(np.abs(raw) > 1e-12):
                return self.popularity_scores, True
            return raw, False

        raise ValueError(f"Unsupported algorithm: {algorithm}")

    def seed_evidence(
        self,
        algorithm: AlgorithmName,
        warm_seed_indices: list[int],
        candidate_idx: int,
    ) -> list[tuple[int, float]]:
        """Return per-seed similarity evidence for one recommended item."""
        if algorithm == "popularity" or not warm_seed_indices:
            return []
        ev: list[tuple[int, float]] = []
        if algorithm == "item_similarity":
            for s_idx in warm_seed_indices:
                sim = float(self.item_sim[s_idx, candidate_idx])
                if sim > 0.0:
                    ev.append((s_idx, round(sim, 6)))
        elif algorithm == "factorization":
            cand_vec = self.item_factors_norm[candidate_idx]
            for s_idx in warm_seed_indices:
                sim = float(np.dot(self.item_factors_norm[s_idx], cand_vec))
                ev.append((s_idx, round(max(-1.0, min(1.0, sim)), 6)))
        ev.sort(key=lambda pair: (-pair[1], pair[0]))
        return ev


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=np.zeros_like(mat, dtype=np.float32), where=norms > 1e-12)


def fit_all_models(
    r_pos: sparse.csr_matrix,
    rating_counts: np.ndarray,
    genres_list: list[tuple[str, ...]],
    *,
    item_sim_shrink: float = 10.0,
    svd_factors: int = 32,
    seed: int = config.DEFAULT_SEED,
    genre_vocab: list[str] | None = None,
    max_neighbors: int = config.ITEM_SIM_MAX_NEIGHBORS,
) -> FittedModels:
    """Fit popularity, sparse item-item similarity, and deterministic PureSVD consistently."""
    n_users = r_pos.shape[0]
    pos_counts = np.asarray(r_pos.sum(axis=0)).ravel().astype(np.int32)
    pop_scores = fit_popularity_scores(pos_counts, rating_counts)
    item_sim = fit_item_similarity_matrix(
        r_pos, shrink=item_sim_shrink, max_neighbors=max_neighbors
    )
    item_factors, s_vals = fit_puresvd_factors(r_pos, n_factors=svd_factors, seed=seed)
    item_factors_norm = _normalize_rows(item_factors)
    novelty_bits, novelty_norm = compute_novelty_bits(pos_counts, n_users=n_users)
    tier_codes, _ = compute_popularity_tiers(pos_counts)
    genre_mat, vocab = encode_genre_matrix(genres_list, genre_vocab=genre_vocab)
    return FittedModels(
        popularity_scores=pop_scores,
        item_sim=item_sim,
        item_factors=item_factors,
        singular_values=s_vals,
        item_factors_norm=item_factors_norm,
        pos_counts=pos_counts,
        rating_counts=rating_counts.astype(np.int32),
        novelty_bits=novelty_bits,
        novelty_norm=novelty_norm,
        tier_codes=tier_codes,
        genre_matrix=genre_mat,
        genre_vocab=vocab,
        item_sim_shrink=float(item_sim_shrink),
        svd_factors=int(item_factors.shape[1]),
    )


class LocalRecommenderBundle:
    """Verified local-only catalog and fitted models backing interactive search/recommend."""

    def __init__(
        self,
        *,
        run_id: str,
        dataset_name: str,
        fit_scope: str,
        catalog_items: list[MovieCatalogItem],
        models: FittedModels,
    ) -> None:
        self.run_id = run_id
        self.dataset_name = dataset_name
        self.fit_scope = fit_scope
        self.catalog_items = catalog_items
        self.models = models
        self.movie_id_to_idx: dict[int, int] = {
            item.movie_id: idx for idx, item in enumerate(catalog_items)
        }
        self._search_titles: list[str] = [item.title.lower() for item in catalog_items]
        self._genre_sets: list[frozenset[str]] = [frozenset(item.genres) for item in catalog_items]

    @property
    def catalog_movie_count(self) -> int:
        return len(self.catalog_items)

    def get_movie(self, movie_id: int) -> MovieCatalogItem | None:
        idx = self.movie_id_to_idx.get(movie_id)
        return self.catalog_items[idx] if idx is not None else None

    def genre_counts(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        for item in self.catalog_items:
            for genre in item.genres:
                counts[genre] = counts.get(genre, 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    def search_movies(
        self,
        *,
        query: str = "",
        genre: str | None = None,
        limit: int = 20,
    ) -> tuple[int, list[MovieCatalogItem]]:
        q = query.strip().lower()
        g_filter = genre.strip().lower() if genre and genre.strip() else None

        scored: list[tuple[int, int, int, int]] = []
        for idx, item in enumerate(self.catalog_items):
            if g_filter and not any(g.lower() == g_filter for g in item.genres):
                continue
            if q:
                title_l = self._search_titles[idx]
                pos = title_l.find(q)
                if pos == -1:
                    continue
                if title_l.startswith(q):
                    rank = 0
                elif f" {q}" in title_l:
                    rank = 1
                else:
                    rank = 2
            else:
                rank = 0
            scored.append((rank, -item.positive_count, -item.rating_count, idx))

        scored.sort()
        total = len(scored)
        items = [self.catalog_items[row[3]] for row in scored[:limit]]
        return total, items

    def recommend(
        self,
        *,
        seed_movie_ids: list[int],
        algorithm: AlgorithmName,
        novelty: float,
        diversity: float,
        k: int,
    ) -> RecommendResponse:
        # Deduplicate seeds preserving user order; fail cleanly if any ID is unknown.
        unique_seed_ids = list(dict.fromkeys(seed_movie_ids))
        missing = [mid for mid in unique_seed_ids if mid not in self.movie_id_to_idx]
        if missing:
            raise KeyError(missing)

        seed_indices = [self.movie_id_to_idx[mid] for mid in unique_seed_ids]
        seed_items = [self.catalog_items[idx] for idx in seed_indices]
        warm_seed_indices = [idx for idx in seed_indices if self.models.pos_counts[idx] > 0]
        cold_seed_ids = [
            self.catalog_items[idx].movie_id
            for idx in seed_indices
            if self.models.pos_counts[idx] == 0
        ]

        warm_arr = np.array(warm_seed_indices, dtype=np.int32)
        raw_scores, used_fallback = self.models.score_profile(algorithm, warm_arr)
        excluded = np.array(seed_indices, dtype=np.int32)

        reranked = rerank_candidates(
            raw_scores,
            excluded_indices=excluded,
            k=k,
            novelty=novelty,
            diversity=diversity,
            novelty_bits=self.models.novelty_bits,
            novelty_norm=self.models.novelty_norm,
            genre_matrix=self.models.genre_matrix,
            tie_break_counts=self.models.rating_counts,
        )

        reason: str
        if used_fallback or algorithm == "popularity":
            reason = "popular_baseline"
        elif algorithm == "item_similarity":
            reason = "item_similarity"
        else:
            reason = "latent_similarity"

        seed_genre_union: set[str] = set()
        for idx in seed_indices:
            seed_genre_union.update(self._genre_sets[idx])

        recommendations: list[RecommendedMovie] = []
        picked_indices: list[int] = []
        tier_counts = {1: 0, 2: 0, 3: 0}

        for rank, entry in enumerate(reranked, start=1):
            item = self.catalog_items[entry.item_idx]
            picked_indices.append(entry.item_idx)
            tc = int(self.models.tier_codes[entry.item_idx])
            if tc in tier_counts:
                tier_counts[tc] += 1

            shared_genres = sorted(seed_genre_union & self._genre_sets[entry.item_idx])
            evidence_pairs = (
                []
                if used_fallback
                else self.models.seed_evidence(algorithm, warm_seed_indices, entry.item_idx)
            )
            matched_seeds = [
                SeedMatchEvidence(
                    seed_movie_id=self.catalog_items[s_idx].movie_id,
                    seed_title=self.catalog_items[s_idx].title,
                    similarity=sim,
                )
                for s_idx, sim in evidence_pairs[:5]
            ]
            recommendations.append(
                RecommendedMovie(
                    rank=rank,
                    movie_id=item.movie_id,
                    title=item.title,
                    year=item.year,
                    genres=item.genres,
                    rating_count=item.rating_count,
                    positive_count=item.positive_count,
                    mean_rating=item.mean_rating,
                    popularity_tier=item.popularity_tier,
                    reason=reason,  # type: ignore[arg-type]
                    base_score=round(entry.base_score, 6),
                    novelty_bits=round(entry.novelty_bits, 6),
                    novelty_score=round(entry.novelty_score, 6),
                    diversity_penalty=round(entry.diversity_penalty, 6),
                    final_score=round(entry.final_score, 6),
                    shared_genres=shared_genres,
                    matched_seeds=matched_seeds,
                )
            )

        n_recs = max(len(recommendations), 1)
        picked_arr = np.array(picked_indices, dtype=np.int32)
        summary = SlateSummary(
            seed_count=len(seed_items),
            cold_seed_ids=cold_seed_ids,
            used_popularity_fallback=used_fallback,
            mean_novelty_bits=round(
                float(np.mean([r.novelty_bits for r in recommendations]))
                if recommendations
                else 0.0,
                6,
            ),
            intra_list_diversity=round(
                compute_intra_list_diversity(picked_arr, self.models.genre_matrix), 6
            ),
            head_share=round(tier_counts[1] / n_recs, 6) if recommendations else 0.0,
            mid_share=round(tier_counts[2] / n_recs, 6) if recommendations else 0.0,
            tail_share=round(tier_counts[3] / n_recs, 6) if recommendations else 0.0,
        )

        return RecommendResponse(
            run_id=self.run_id,
            algorithm=algorithm,
            novelty=novelty,
            diversity=diversity,
            k=k,
            seeds=seed_items,
            recommendations=recommendations,
            slate_summary=summary,
        )


def build_local_bundle(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    *,
    run_id: str,
    dataset_name: str,
    item_sim_shrink: float,
    svd_factors: int,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
    seed: int = config.DEFAULT_SEED,
) -> LocalRecommenderBundle:
    """Fit serving models across the full local dataset over the complete movie catalog."""
    movies_sorted = movies_df.sort_values("movieId", kind="stable").reset_index(drop=True)
    movie_ids = movies_sorted["movieId"].to_numpy(dtype=np.int64)
    m2i = {int(mid): idx for idx, mid in enumerate(movie_ids)}
    n_items = len(movie_ids)

    users = np.sort(ratings_df["userId"].unique())
    u2i = {int(uid): idx for idx, uid in enumerate(users)}
    n_users = len(users)

    # All-rating stats per movie
    grouped = ratings_df.groupby("movieId")["rating"].agg(["count", "mean"])
    rating_counts = np.zeros(n_items, dtype=np.int32)
    mean_ratings: list[float | None] = [None] * n_items
    for mid, row in grouped.iterrows():
        idx = m2i.get(int(mid))
        if idx is not None:
            rating_counts[idx] = int(row["count"])
            mean_ratings[idx] = round(float(row["mean"]), 4)

    pos_df = ratings_df[ratings_df["rating"] >= relevance_threshold]
    rows = pos_df["userId"].map(u2i).to_numpy(dtype=np.int32)
    cols = pos_df["movieId"].map(m2i).to_numpy(dtype=np.int32)
    data = np.ones(len(pos_df), dtype=np.float32)
    r_pos = sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))

    genres_list = [parse_genres(str(g)) for g in movies_sorted["genres"]]
    models = fit_all_models(
        r_pos,
        rating_counts,
        genres_list,
        item_sim_shrink=item_sim_shrink,
        svd_factors=svd_factors,
        seed=seed,
    )

    catalog_items: list[MovieCatalogItem] = []
    for idx in range(n_items):
        raw_title = str(movies_sorted.at[idx, "title"])
        tier = TIER_CODE_TO_NAME[int(models.tier_codes[idx])]
        catalog_items.append(
            MovieCatalogItem(
                movie_id=int(movie_ids[idx]),
                title=raw_title,
                year=parse_title_year(raw_title),
                genres=list(genres_list[idx]),
                rating_count=int(rating_counts[idx]),
                positive_count=int(models.pos_counts[idx]),
                mean_rating=mean_ratings[idx],
                popularity_tier=tier,
                novelty_bits=round(float(models.novelty_bits[idx]), 6),
            )
        )

    return LocalRecommenderBundle(
        run_id=run_id,
        dataset_name=dataset_name,
        fit_scope="full_local_dataset",
        catalog_items=catalog_items,
        models=models,
    )


def save_local_bundle(bundle: LocalRecommenderBundle, model_dir: Path) -> dict[str, Any]:
    """Persist local-only serving bundle with SHA-256 manifest verification."""
    model_dir.mkdir(parents=True, exist_ok=True)
    m = bundle.models

    arrays_path = model_dir / MODEL_ARRAYS_FILENAME
    np.savez_compressed(
        arrays_path,
        popularity_scores=m.popularity_scores,
        item_sim_data=m.item_sim.data,
        item_sim_indices=m.item_sim.indices,
        item_sim_indptr=m.item_sim.indptr,
        item_sim_shape=np.array(m.item_sim.shape, dtype=np.int64),
        item_factors=m.item_factors,
        singular_values=m.singular_values,
        pos_counts=m.pos_counts,
        rating_counts=m.rating_counts,
        novelty_bits=m.novelty_bits,
        novelty_norm=m.novelty_norm,
        tier_codes=m.tier_codes,
        genre_matrix=m.genre_matrix,
    )

    catalog_path = model_dir / MODEL_CATALOG_FILENAME
    catalog_payload = [item.model_dump() for item in bundle.catalog_items]
    catalog_path.write_text(json.dumps(catalog_payload, ensure_ascii=False) + "\n", "utf-8")

    metadata_path = model_dir / MODEL_METADATA_FILENAME
    metadata = {
        "schema_version": MODEL_BUNDLE_SCHEMA_VERSION,
        "run_id": bundle.run_id,
        "dataset_name": bundle.dataset_name,
        "fit_scope": bundle.fit_scope,
        "n_movies": bundle.catalog_movie_count,
        "item_sim_shrink": m.item_sim_shrink,
        "svd_factors": m.svd_factors,
        "genre_vocab": m.genre_vocab,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", "utf-8")

    file_sha256: dict[str, str] = {}
    for fname in (MODEL_ARRAYS_FILENAME, MODEL_CATALOG_FILENAME, MODEL_METADATA_FILENAME):
        _, _, sha = compute_file_hashes(model_dir / fname)
        file_sha256[fname] = sha

    manifest = {
        "schema_version": MODEL_BUNDLE_SCHEMA_VERSION,
        "run_id": bundle.run_id,
        "dataset_name": bundle.dataset_name,
        "file_sha256": file_sha256,
        "built_at_utc": datetime.now(UTC).isoformat(),
    }
    manifest_path = model_dir / MODEL_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")
    return manifest


def load_local_bundle(model_dir: Path) -> LocalRecommenderBundle:
    """Verify SHA-256 manifest and load local recommender bundle; raise on missing/corrupt."""
    if not model_dir.exists():
        raise DatasetUnavailableError(
            "Local recommender model is not built yet. Run `tastemap bootstrap && tastemap build`."
        )
    manifest_path = model_dir / MODEL_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise DataIntegrityError(
            "Local model directory exists without manifest.json; run `tastemap build`."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataIntegrityError(f"Corrupt local model manifest JSON: {exc}") from exc

    if manifest.get("schema_version") != MODEL_BUNDLE_SCHEMA_VERSION:
        raise DataIntegrityError(
            f"Unsupported local model schema version: {manifest.get('schema_version')}"
        )
    expected_hashes = manifest.get("file_sha256")
    if not isinstance(expected_hashes, dict):
        raise DataIntegrityError("Local model manifest missing file_sha256 map")

    for fname in (MODEL_ARRAYS_FILENAME, MODEL_CATALOG_FILENAME, MODEL_METADATA_FILENAME):
        fpath = model_dir / fname
        if not fpath.is_file():
            raise DataIntegrityError(f"Local model missing required file: {fname}")
        exp_sha = expected_hashes.get(fname)
        if not isinstance(exp_sha, str) or not exp_sha:
            raise DataIntegrityError(f"Local model manifest missing SHA-256 for {fname}")
        _, _, actual_sha = compute_file_hashes(fpath)
        if actual_sha != exp_sha:
            raise DataIntegrityError(f"Checksum mismatch for local model file: {fname}")

    try:
        metadata = json.loads((model_dir / MODEL_METADATA_FILENAME).read_text(encoding="utf-8"))
        raw_catalog = json.loads((model_dir / MODEL_CATALOG_FILENAME).read_text(encoding="utf-8"))
        catalog_items = [MovieCatalogItem.model_validate(row) for row in raw_catalog]
        with np.load(model_dir / MODEL_ARRAYS_FILENAME, allow_pickle=False) as npz:
            shape_arr = npz["item_sim_shape"]
            item_sim = sparse.csr_matrix(
                (npz["item_sim_data"], npz["item_sim_indices"], npz["item_sim_indptr"]),
                shape=(int(shape_arr[0]), int(shape_arr[1])),
            )
            item_factors = npz["item_factors"]
            models = FittedModels(
                popularity_scores=npz["popularity_scores"],
                item_sim=item_sim,
                item_factors=item_factors,
                singular_values=npz["singular_values"],
                item_factors_norm=_normalize_rows(item_factors),
                pos_counts=npz["pos_counts"],
                rating_counts=npz["rating_counts"],
                novelty_bits=npz["novelty_bits"],
                novelty_norm=npz["novelty_norm"],
                tier_codes=npz["tier_codes"],
                genre_matrix=npz["genre_matrix"],
                genre_vocab=list(metadata["genre_vocab"]),
                item_sim_shrink=float(metadata["item_sim_shrink"]),
                svd_factors=int(metadata["svd_factors"]),
            )
    except Exception as exc:
        raise DataIntegrityError(f"Failed to load local model bundle: {exc}") from exc

    n_items = len(catalog_items)
    if (
        models.popularity_scores.shape != (n_items,)
        or models.item_sim.shape != (n_items, n_items)
        or models.item_factors.shape[0] != n_items
        or models.genre_matrix.shape[0] != n_items
    ):
        raise DataIntegrityError("Local model array shapes do not match catalog length")

    return LocalRecommenderBundle(
        run_id=str(metadata["run_id"]),
        dataset_name=str(metadata["dataset_name"]),
        fit_scope=str(metadata["fit_scope"]),
        catalog_items=catalog_items,
        models=models,
    )


def compute_bundle_fingerprint(models: FittedModels) -> str:
    """Short SHA-256 fingerprint of fitted model arrays (for reproducibility checks)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(models.popularity_scores).tobytes())
    h.update(np.ascontiguousarray(models.item_sim.data).tobytes())
    h.update(np.ascontiguousarray(models.item_factors).tobytes())
    return h.hexdigest()
