"""Typed Pydantic v2 schemas for TasteMap artifacts and FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AlgorithmName = Literal["popularity", "item_similarity", "factorization"]
ServiceMode = Literal["full", "benchmark_only"]
PopularityTier = Literal["head", "mid", "tail", "cold"]
SplitName = Literal["global_chronological_strict", "per_user_chronological"]


class ErrorDetail(BaseModel):
    """Structured error body returned on unavailable or corrupt local state."""

    code: str
    message: str
    action: str | None = None


class HealthResponse(BaseModel):
    """Service liveness and mode status."""

    status: Literal["ok", "degraded"]
    mode: ServiceMode
    local_model_ready: bool
    benchmark_ready: bool
    schema_version: str
    run_id: str | None = None
    error: str | None = None


class RatingBucket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rating: float
    count: int


class ActivityBucket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    min_events: int
    max_events: int | None
    n_users: int
    share_users: float


class YearCount(BaseModel):
    model_config = ConfigDict(extra="forbid")

    year: int
    n_ratings: int


class GenreShare(BaseModel):
    model_config = ConfigDict(extra="forbid")

    genre: str
    n_movies: int
    n_ratings: int
    share_ratings: float


class DatasetSummary(BaseModel):
    """Strictly aggregate dataset statistics (zero source records)."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str
    source_generated_on: str
    n_ratings: int
    n_movies_catalog: int
    n_movies_rated: int
    n_users: int
    n_positive_ratings: int
    positive_rate: float
    rating_mean: float
    rating_std: float
    min_date_utc: str
    max_date_utc: str
    sparsity: float
    item_popularity_gini: float
    top_10pct_item_rating_share: float
    rating_histogram: list[RatingBucket]
    user_activity_buckets: list[ActivityBucket]
    yearly_ratings: list[YearCount]
    genre_shares: list[GenreShare]


class SplitSummary(BaseModel):
    """Chronological leakage-safe holdout boundary and partition counts."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["global_chronological_strict"]
    train_fraction_target: float
    cutoff_timestamp_utc: str
    train_min_date_utc: str
    train_max_date_utc: str
    test_min_date_utc: str
    test_max_date_utc: str
    strict_time_separation: bool
    n_train_events: int
    n_test_events: int
    n_train_positives: int
    n_test_positives: int
    n_train_users: int
    n_test_users: int
    n_warm_eval_users: int
    n_cold_eval_users: int
    n_train_items: int
    n_test_items: int
    n_cold_test_items: int
    n_head_items: int
    n_mid_items: int
    n_tail_items: int
    head_max_rank_share: float
    mid_max_rank_share: float


class ColdStartAudit(BaseModel):
    """Cold-start user and unseen-item audit computed strictly on test vs train."""

    model_config = ConfigDict(extra="forbid")

    cold_user_count: int
    total_test_eval_users: int
    cold_user_share: float
    cold_user_positive_event_share: float
    cold_item_count: int
    total_test_items: int
    cold_item_share: float
    cold_item_test_positive_share: float
    warm_item_recall_ceiling: float
    note: str


class ConfidenceInterval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: float
    ci_low: float
    ci_high: float


class SliceMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slice: str
    description: str
    definition_basis: str


class BenchmarkMetricRow(BaseModel):
    """Aggregate evaluation metrics for one (algorithm, slice, k) cell."""

    model_config = ConfigDict(extra="forbid")

    algorithm: AlgorithmName
    slice: str
    k: int
    n_users: int
    recall_at_k: float
    recall_ci_low: float
    recall_ci_high: float
    ndcg_at_k: float
    ndcg_ci_low: float
    ndcg_ci_high: float
    hit_rate_at_k: float
    precision_at_k: float
    catalog_coverage_at_k: float
    novelty_at_k_bits: float
    diversity_at_k: float
    fallback_rate: float
    head_rec_share: float
    mid_rec_share: float
    tail_rec_share: float


class TradeoffPoint(BaseModel):
    """Aggregate novelty/diversity re-ranking sweep point evaluated on warm users."""

    model_config = ConfigDict(extra="forbid")

    algorithm: AlgorithmName
    k: int
    novelty_weight: float
    diversity_weight: float
    recall_at_k: float
    ndcg_at_k: float
    catalog_coverage_at_k: float
    novelty_at_k_bits: float
    diversity_at_k: float
    head_rec_share: float
    tail_rec_share: float


class HyperparamSummary(BaseModel):
    """Chronological validation selection record (no test leakage)."""

    model_config = ConfigDict(extra="forbid")

    algorithm: AlgorithmName
    method: str
    validation_ndcg_at_10: float
    validation_recall_at_10: float
    selected_params: dict[str, int | float | str]


class SensitivitySplitResult(BaseModel):
    """Supplementary per-user chronological holdout sensitivity diagnostic."""

    model_config = ConfigDict(extra="forbid")

    split: Literal["per_user_chronological"]
    description: str
    global_time_separated: bool
    train_fraction_per_user: float
    n_train_events: int
    n_test_events: int
    n_train_items: int
    n_warm_eval_users: int
    n_cold_test_items: int
    cold_item_test_positive_share: float
    warm_item_recall_ceiling: float
    results: list[BenchmarkMetricRow]


class BenchmarkArtifact(BaseModel):
    """Committed safe aggregate benchmark artifact (zero MovieLens source records)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    run_id: str
    dataset_name: str
    dataset_archive_md5: str
    dataset_archive_sha256: str
    source_landing_url: str
    source_citation: str
    source_terms_summary: str
    privacy_attestation: str
    seed: int
    relevance_threshold: float
    ranking_mode: str
    k_values: list[int]
    bootstrap_samples: int
    dataset_summary: DatasetSummary
    split_summary: SplitSummary
    cold_start_audit: ColdStartAudit
    validation_selection: list[HyperparamSummary]
    slices_metadata: list[SliceMetadata]
    results: list[BenchmarkMetricRow]
    tradeoff_sweep: list[TradeoffPoint]
    sensitivity_splits: list[SensitivitySplitResult] = Field(default_factory=list)


class MetaResponse(BaseModel):
    """Service metadata and capability summary for UI/clients."""

    schema_version: str
    mode: ServiceMode
    local_model_ready: bool
    bootstrap_required: bool
    run_id: str | None
    dataset_name: str
    source_landing_url: str
    source_citation: str
    source_terms_summary: str
    algorithms: list[AlgorithmName]
    splits: list[SplitName]
    slices: list[str]
    k_values: list[int]
    catalog_movie_count: int | None = None
    bootstrap_command: str


class AlgorithmInfo(BaseModel):
    """Algorithm descriptor, validation selection, and serving behavior."""

    name: AlgorithmName
    label: str
    family: str
    description: str
    cold_start_behavior: str
    uses_seeds: bool
    selected_params: dict[str, int | float | str]
    validation_ndcg_at_10: float | None = None
    validation_recall_at_10: float | None = None


class AlgorithmsResponse(BaseModel):
    run_id: str | None
    algorithms: list[AlgorithmInfo]


class NumericControlSpec(BaseModel):
    name: str
    label: str
    min: float
    max: float
    step: float
    default: float
    description: str


class ControlsResponse(BaseModel):
    """Supported recommendation and benchmark controls for interactive clients."""

    algorithm_default: AlgorithmName
    algorithms: list[AlgorithmName]
    k_control: NumericControlSpec
    novelty_control: NumericControlSpec
    diversity_control: NumericControlSpec
    max_seed_movies: int
    tradeoff_grid: list[float]
    rerank_formula: str
    novelty_rerank_scale: float
    diversity_rerank_scale: float
    benchmark_k_values: list[int]
    benchmark_splits: list[SplitName]
    benchmark_slices: list[str]
    baseline_default: AlgorithmName


class SliceCountInfo(BaseModel):
    slice: str
    description: str
    definition_basis: str
    n_users: int


class SlicesResponse(BaseModel):
    run_id: str
    split: SplitName
    slices: list[SliceCountInfo]


class ComparisonRow(BaseModel):
    """Dynamic slice/algorithm row including exact delta vs the requested baseline."""

    algorithm: AlgorithmName
    slice: str
    k: int
    n_users: int
    recall_at_k: float
    recall_ci_low: float
    recall_ci_high: float
    recall_delta_vs_baseline: float
    recall_relative_pct: float | None
    ndcg_at_k: float
    ndcg_ci_low: float
    ndcg_ci_high: float
    ndcg_delta_vs_baseline: float
    ndcg_relative_pct: float | None
    hit_rate_at_k: float
    precision_at_k: float
    catalog_coverage_at_k: float
    coverage_delta_vs_baseline: float
    novelty_at_k_bits: float
    novelty_delta_vs_baseline: float
    diversity_at_k: float
    diversity_delta_vs_baseline: float
    fallback_rate: float
    head_rec_share: float
    mid_rec_share: float
    tail_rec_share: float


class BenchmarkCompareResponse(BaseModel):
    """Dynamic slice/algorithm comparison payload usable without local data."""

    run_id: str
    split: SplitName
    slice: str
    slice_description: str
    k: int
    baseline: AlgorithmName
    rows: list[ComparisonRow]
    winners: dict[str, AlgorithmName]


class TradeoffResponse(BaseModel):
    """Filtered novelty/diversity trade-off points."""

    run_id: str
    k: int
    algorithm: AlgorithmName | None = None
    points: list[TradeoffPoint]


class GenreCount(BaseModel):
    genre: str
    n_movies: int


class GenresResponse(BaseModel):
    genres: list[GenreCount]


class MovieCatalogItem(BaseModel):
    """Local-only movie catalog entry (never serialized into git or aggregate artifacts)."""

    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    rating_count: int
    positive_count: int
    mean_rating: float | None
    popularity_tier: PopularityTier
    novelty_bits: float


class MovieSearchResponse(BaseModel):
    query: str
    genre: str | None
    total_matches: int
    items: list[MovieCatalogItem]


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed_movie_ids: list[int] = Field(..., min_length=1, max_length=20)
    algorithm: AlgorithmName = "factorization"
    novelty: float = Field(default=0.0, ge=0.0, le=1.0)
    diversity: float = Field(default=0.0, ge=0.0, le=1.0)
    k: int = Field(default=10, ge=1, le=50)


class SeedMatchEvidence(BaseModel):
    seed_movie_id: int
    seed_title: str
    similarity: float


class RecommendedMovie(BaseModel):
    rank: int
    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    rating_count: int
    positive_count: int
    mean_rating: float | None
    popularity_tier: PopularityTier
    reason: Literal["latent_similarity", "item_similarity", "popular_baseline"]
    base_score: float
    novelty_bits: float
    novelty_score: float
    diversity_penalty: float
    final_score: float
    shared_genres: list[str]
    matched_seeds: list[SeedMatchEvidence]


class SlateSummary(BaseModel):
    seed_count: int
    cold_seed_ids: list[int]
    used_popularity_fallback: bool
    mean_novelty_bits: float
    intra_list_diversity: float
    head_share: float
    mid_share: float
    tail_share: float


class RecommendResponse(BaseModel):
    run_id: str
    algorithm: AlgorithmName
    novelty: float
    diversity: float
    k: int
    seeds: list[MovieCatalogItem]
    recommendations: list[RecommendedMovie]
    slate_summary: SlateSummary
