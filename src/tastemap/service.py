"""Typed FastAPI service supporting both benchmark-only clean clones and full local mode."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from tastemap import config
from tastemap.bootstrap import DataIntegrityError, DatasetUnavailableError
from tastemap.models import LocalRecommenderBundle, load_local_bundle
from tastemap.pipeline import load_verified_benchmark
from tastemap.schemas import (
    AlgorithmInfo,
    AlgorithmName,
    AlgorithmsResponse,
    BenchmarkArtifact,
    BenchmarkCompareResponse,
    BenchmarkMetricRow,
    ComparisonRow,
    ControlsResponse,
    ErrorDetail,
    GenreCount,
    GenresResponse,
    HealthResponse,
    MetaResponse,
    MovieCatalogItem,
    MovieSearchResponse,
    NumericControlSpec,
    RecommendRequest,
    RecommendResponse,
    ServiceMode,
    SliceCountInfo,
    SlicesResponse,
    SplitName,
    TradeoffResponse,
)

BOOTSTRAP_COMMAND = "uv run tastemap bootstrap && uv run tastemap build"

ALGORITHM_DOCS: dict[AlgorithmName, dict[str, object]] = {
    "popularity": {
        "label": "Popularity baseline",
        "family": "non_personalized_baseline",
        "description": (
            "Ranks movies by positive interaction count (rating >= 4.0) with total rating count "
            "as a deterministic tie-breaker. Serves as the cold-start fallback."
        ),
        "cold_start_behavior": "Always produces rankings; ignores user history and seeds.",
        "uses_seeds": False,
    },
    "item_similarity": {
        "label": "Item-item similarity (ItemKNN)",
        "family": "neighborhood_collaborative_filtering",
        "description": (
            "Sparse shrunk cosine co-occurrence over binary positive interactions, retaining the "
            "top-N strongest neighbors per movie."
        ),
        "cold_start_behavior": (
            "Falls back to popularity when a user or all selected seeds have zero positive "
            "interactions in the fitted dataset."
        ),
        "uses_seeds": True,
    },
    "factorization": {
        "label": "Matrix factorization (PureSVD)",
        "family": "latent_factor_collaborative_filtering",
        "description": (
            "Deterministic truncated SVD over the binary positive interaction matrix. User "
            "profiles and movie seeds fold into the same latent factor space."
        ),
        "cold_start_behavior": (
            "Falls back to popularity when a user or all selected seeds have zero positive "
            "interactions in the fitted dataset."
        ),
        "uses_seeds": True,
    },
}


@dataclass
class AppState:
    paths: config.AppPaths
    benchmark: BenchmarkArtifact | None = None
    benchmark_error: str | None = None
    bundle: LocalRecommenderBundle | None = None
    local_model_error: str | None = None

    @property
    def mode(self) -> ServiceMode:
        return "full" if self.bundle is not None else "benchmark_only"

    @property
    def is_healthy(self) -> bool:
        return self.benchmark is not None and self.local_model_error is None

    def load(self) -> None:
        self.benchmark = None
        self.benchmark_error = None
        self.bundle = None
        self.local_model_error = None

        try:
            self.benchmark = load_verified_benchmark(self.paths.benchmark_path)
        except (DatasetUnavailableError, DataIntegrityError) as exc:
            self.benchmark_error = str(exc)

        try:
            self.bundle = load_local_bundle(self.paths.model_dir)
        except DatasetUnavailableError:
            # Expected clean-clone benchmark-only mode (no local model built).
            self.bundle = None
            self.local_model_error = None
        except DataIntegrityError as exc:
            # Corrupt local model must fail visibly instead of silently degrading.
            self.bundle = None
            self.local_model_error = str(exc)

    def require_benchmark(self) -> BenchmarkArtifact:
        if self.benchmark is None:
            code = "benchmark_corrupt" if self.benchmark_error else "benchmark_unavailable"
            raise HTTPException(
                status_code=503,
                detail=ErrorDetail(
                    code=code,
                    message=self.benchmark_error or "Aggregate benchmark artifact is unavailable.",
                    action="Run `uv run tastemap bootstrap && uv run tastemap build`.",
                ).model_dump(),
            )
        return self.benchmark

    def require_local_bundle(self) -> LocalRecommenderBundle:
        if self.local_model_error is not None:
            raise HTTPException(
                status_code=503,
                detail=ErrorDetail(
                    code="local_model_corrupt",
                    message=self.local_model_error,
                    action="Rebuild local model with `uv run tastemap build`.",
                ).model_dump(),
            )
        if self.bundle is None:
            raise HTTPException(
                status_code=503,
                detail=ErrorDetail(
                    code="local_model_unavailable",
                    message=(
                        "Interactive recommendations require the local MovieLens dataset and "
                        "fitted model bundle (not included in Git)."
                    ),
                    action=f"Run `{BOOTSTRAP_COMMAND}` locally.",
                ).model_dump(),
            )
        return self.bundle


def _parse_cors_origins() -> list[str]:
    raw = os.environ.get(
        "TASTEMAP_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _rows_for_split(artifact: BenchmarkArtifact, split: SplitName) -> list[BenchmarkMetricRow]:
    if split == "global_chronological_strict":
        return artifact.results
    for item in artifact.sensitivity_splits:
        if item.split == split:
            return item.results
    raise HTTPException(
        status_code=404,
        detail=ErrorDetail(
            code="split_not_found",
            message=f"Split {split!r} is not present in this benchmark artifact.",
        ).model_dump(),
    )


def _available_splits(artifact: BenchmarkArtifact) -> list[SplitName]:
    splits: list[SplitName] = ["global_chronological_strict"]
    for item in artifact.sensitivity_splits:
        if item.split not in splits:
            splits.append(item.split)
    return splits


def create_app(paths: config.AppPaths | None = None) -> FastAPI:
    """Create a configured FastAPI instance with zero network fetches during serving."""
    resolved_paths = paths or config.AppPaths.from_env()
    state = AppState(paths=resolved_paths)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.load()
        yield

    # Load immediately so TestClient works with or without lifespan context manager.
    state.load()

    app = FastAPI(
        title="TasteMap API",
        version=config.SCHEMA_VERSION,
        description=(
            "Leakage-safe MovieLens recommender benchmark API and local interactive "
            "seed recommender. Zero user-data retention."
        ),
        lifespan=lifespan,
    )
    app.state.tastemap = state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        err = state.benchmark_error or state.local_model_error
        payload = HealthResponse(
            status="ok" if state.is_healthy else "degraded",
            mode=state.mode,
            local_model_ready=state.bundle is not None,
            benchmark_ready=state.benchmark is not None,
            schema_version=config.SCHEMA_VERSION,
            run_id=state.benchmark.run_id if state.benchmark else None,
            error=err,
        )
        if not state.is_healthy:
            raise HTTPException(status_code=503, detail=payload.model_dump())
        return payload

    @app.get("/api/meta", response_model=MetaResponse)
    def meta() -> MetaResponse:
        bench = state.benchmark
        return MetaResponse(
            schema_version=config.SCHEMA_VERSION,
            mode=state.mode,
            local_model_ready=state.bundle is not None,
            bootstrap_required=state.bundle is None,
            run_id=bench.run_id if bench else None,
            dataset_name=bench.dataset_name if bench else config.DATASET_NAME,
            source_landing_url=config.DATASET_LANDING_URL,
            source_citation=config.DATASET_CITATION,
            source_terms_summary=config.DATASET_TERMS_SUMMARY,
            algorithms=list(config.ALGORITHMS),
            splits=_available_splits(bench) if bench else ["global_chronological_strict"],
            slices=list(config.PRIMARY_SLICES),
            k_values=list(bench.k_values) if bench else list(config.DEFAULT_K_VALUES),
            catalog_movie_count=state.bundle.catalog_movie_count if state.bundle else None,
            bootstrap_command=BOOTSTRAP_COMMAND,
        )

    @app.get("/api/algorithms", response_model=AlgorithmsResponse)
    def algorithms() -> AlgorithmsResponse:
        bench = state.benchmark
        val_by_algo = {row.algorithm: row for row in bench.validation_selection} if bench else {}
        items: list[AlgorithmInfo] = []
        for algo in config.ALGORITHMS:
            doc = ALGORITHM_DOCS[algo]
            val = val_by_algo.get(algo)
            items.append(
                AlgorithmInfo(
                    name=algo,
                    label=str(doc["label"]),
                    family=str(doc["family"]),
                    description=str(doc["description"]),
                    cold_start_behavior=str(doc["cold_start_behavior"]),
                    uses_seeds=bool(doc["uses_seeds"]),
                    selected_params=dict(val.selected_params) if val else {},
                    validation_ndcg_at_10=val.validation_ndcg_at_10 if val else None,
                    validation_recall_at_10=val.validation_recall_at_10 if val else None,
                )
            )
        return AlgorithmsResponse(run_id=bench.run_id if bench else None, algorithms=items)

    @app.get("/api/controls", response_model=ControlsResponse)
    def controls() -> ControlsResponse:
        bench = state.benchmark
        return ControlsResponse(
            algorithm_default="factorization",
            algorithms=list(config.ALGORITHMS),
            k_control=NumericControlSpec(
                name="k",
                label="Slate size (K)",
                min=1,
                max=50,
                step=1,
                default=10,
                description="Number of ranked movie recommendations to return.",
            ),
            novelty_control=NumericControlSpec(
                name="novelty",
                label="Novelty weight",
                min=0.0,
                max=1.0,
                step=0.05,
                default=0.0,
                description=(
                    "Shifts ranking toward higher self-information (-log2 p(i)) less-popular items."
                ),
            ),
            diversity_control=NumericControlSpec(
                name="diversity",
                label="Diversity weight",
                min=0.0,
                max=1.0,
                step=0.05,
                default=0.0,
                description=(
                    "Applies greedy MMR penalty using pairwise genre Jaccard similarity "
                    "against already-selected recommendations."
                ),
            ),
            max_seed_movies=20,
            tradeoff_grid=list(config.TRADEOFF_GRID),
            rerank_formula=(
                "final_score(i) = (1 - 0.6 * novelty) * base_score(i) "
                "+ (0.6 * novelty) * novelty_score(i) "
                "- (0.6 * diversity) * max_{j in selected} genre_jaccard(i, j)"
            ),
            novelty_rerank_scale=config.NOVELTY_RERANK_SCALE,
            diversity_rerank_scale=config.DIVERSITY_RERANK_SCALE,
            benchmark_k_values=list(bench.k_values) if bench else list(config.DEFAULT_K_VALUES),
            benchmark_splits=_available_splits(bench) if bench else ["global_chronological_strict"],
            benchmark_slices=list(config.PRIMARY_SLICES),
            baseline_default="popularity",
        )

    @app.get("/api/benchmark", response_model=BenchmarkArtifact)
    def get_benchmark() -> BenchmarkArtifact:
        return state.require_benchmark()

    @app.get("/api/benchmark/slices", response_model=SlicesResponse)
    def get_benchmark_slices(
        split: Annotated[SplitName, Query()] = "global_chronological_strict",
    ) -> SlicesResponse:
        bench = state.require_benchmark()
        rows = _rows_for_split(bench, split)
        ref_k = 10 if 10 in bench.k_values else bench.k_values[0]
        counts_by_slice: dict[str, int] = {}
        for row in rows:
            if row.k == ref_k and row.slice not in counts_by_slice:
                counts_by_slice[row.slice] = row.n_users
        return SlicesResponse(
            run_id=bench.run_id,
            split=split,
            slices=[
                SliceCountInfo(
                    slice=meta.slice,
                    description=meta.description,
                    definition_basis=meta.definition_basis,
                    n_users=counts_by_slice.get(meta.slice, 0),
                )
                for meta in bench.slices_metadata
            ],
        )

    @app.get("/api/benchmark/compare", response_model=BenchmarkCompareResponse)
    def compare_benchmark(
        slice: Annotated[str, Query()] = "all_warm",
        k: Annotated[int, Query(ge=1, le=50)] = 10,
        baseline: Annotated[AlgorithmName, Query()] = "popularity",
        split: Annotated[SplitName, Query()] = "global_chronological_strict",
    ) -> BenchmarkCompareResponse:
        bench = state.require_benchmark()
        slice_meta = {m.slice: m.description for m in bench.slices_metadata}
        if slice not in slice_meta:
            raise HTTPException(
                status_code=422,
                detail=ErrorDetail(
                    code="invalid_slice",
                    message=f"Unknown slice {slice!r}. Allowed: {sorted(slice_meta)}",
                ).model_dump(),
            )
        if k not in bench.k_values:
            raise HTTPException(
                status_code=422,
                detail=ErrorDetail(
                    code="invalid_k",
                    message=f"k={k} is not precomputed. Allowed: {bench.k_values}",
                ).model_dump(),
            )

        rows = _rows_for_split(bench, split)
        matching = [r for r in rows if r.slice == slice and r.k == k]
        by_algo = {r.algorithm: r for r in matching}
        if baseline not in by_algo:
            raise HTTPException(
                status_code=404,
                detail=ErrorDetail(
                    code="baseline_not_found",
                    message=f"Baseline {baseline!r} missing for slice={slice}, k={k}",
                ).model_dump(),
            )
        base = by_algo[baseline]

        def _rel_pct(val: float, ref: float) -> float | None:
            if abs(ref) <= 1e-12:
                return None
            return round(((val - ref) / ref) * 100.0, 2)

        comparison_rows: list[ComparisonRow] = []
        for algo in config.ALGORITHMS:
            row = by_algo.get(algo)
            if row is None:
                continue
            comparison_rows.append(
                ComparisonRow(
                    algorithm=row.algorithm,
                    slice=row.slice,
                    k=row.k,
                    n_users=row.n_users,
                    recall_at_k=row.recall_at_k,
                    recall_ci_low=row.recall_ci_low,
                    recall_ci_high=row.recall_ci_high,
                    recall_delta_vs_baseline=round(row.recall_at_k - base.recall_at_k, 6),
                    recall_relative_pct=_rel_pct(row.recall_at_k, base.recall_at_k),
                    ndcg_at_k=row.ndcg_at_k,
                    ndcg_ci_low=row.ndcg_ci_low,
                    ndcg_ci_high=row.ndcg_ci_high,
                    ndcg_delta_vs_baseline=round(row.ndcg_at_k - base.ndcg_at_k, 6),
                    ndcg_relative_pct=_rel_pct(row.ndcg_at_k, base.ndcg_at_k),
                    hit_rate_at_k=row.hit_rate_at_k,
                    precision_at_k=row.precision_at_k,
                    catalog_coverage_at_k=row.catalog_coverage_at_k,
                    coverage_delta_vs_baseline=round(
                        row.catalog_coverage_at_k - base.catalog_coverage_at_k, 6
                    ),
                    novelty_at_k_bits=row.novelty_at_k_bits,
                    novelty_delta_vs_baseline=round(
                        row.novelty_at_k_bits - base.novelty_at_k_bits, 6
                    ),
                    diversity_at_k=row.diversity_at_k,
                    diversity_delta_vs_baseline=round(row.diversity_at_k - base.diversity_at_k, 6),
                    fallback_rate=row.fallback_rate,
                    head_rec_share=row.head_rec_share,
                    mid_rec_share=row.mid_rec_share,
                    tail_rec_share=row.tail_rec_share,
                )
            )

        winners: dict[str, AlgorithmName] = {}
        if comparison_rows:
            algo_order = {a: i for i, a in enumerate(config.ALGORITHMS)}
            for metric_name, attr in (
                ("recall_at_k", "recall_at_k"),
                ("ndcg_at_k", "ndcg_at_k"),
                ("catalog_coverage_at_k", "catalog_coverage_at_k"),
                ("novelty_at_k_bits", "novelty_at_k_bits"),
                ("diversity_at_k", "diversity_at_k"),
            ):
                winner = max(
                    comparison_rows,
                    key=lambda r, a=attr: (getattr(r, a), -algo_order[r.algorithm]),
                )
                winners[metric_name] = winner.algorithm

        return BenchmarkCompareResponse(
            run_id=bench.run_id,
            split=split,
            slice=slice,
            slice_description=slice_meta[slice],
            k=k,
            baseline=baseline,
            rows=comparison_rows,
            winners=winners,
        )

    @app.get("/api/benchmark/tradeoff", response_model=TradeoffResponse)
    def get_tradeoff(
        k: Annotated[int, Query(ge=1, le=50)] = 10,
        algorithm: Annotated[AlgorithmName | None, Query()] = None,
    ) -> TradeoffResponse:
        bench = state.require_benchmark()
        points = [
            p
            for p in bench.tradeoff_sweep
            if p.k == k and (algorithm is None or p.algorithm == algorithm)
        ]
        if not points:
            avail_k = sorted({p.k for p in bench.tradeoff_sweep})
            raise HTTPException(
                status_code=422,
                detail=ErrorDetail(
                    code="tradeoff_k_not_found",
                    message=f"No tradeoff sweep points for k={k}. Available k values: {avail_k}",
                ).model_dump(),
            )
        return TradeoffResponse(
            run_id=bench.run_id,
            k=k,
            algorithm=algorithm,
            points=points,
        )

    @app.get("/api/movies/genres", response_model=GenresResponse)
    def list_genres() -> GenresResponse:
        bundle = state.require_local_bundle()
        return GenresResponse(
            genres=[GenreCount(genre=g, n_movies=c) for g, c in bundle.genre_counts()]
        )

    @app.get("/api/movies/search", response_model=MovieSearchResponse)
    def search_movies(
        q: Annotated[str, Query(max_length=120)] = "",
        genre: Annotated[str | None, Query(max_length=40)] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ) -> MovieSearchResponse:
        bundle = state.require_local_bundle()
        total, items = bundle.search_movies(query=q, genre=genre, limit=limit)
        return MovieSearchResponse(query=q, genre=genre, total_matches=total, items=items)

    @app.get("/api/movies/{movie_id}", response_model=MovieCatalogItem)
    def get_movie(movie_id: int) -> MovieCatalogItem:
        bundle = state.require_local_bundle()
        item = bundle.get_movie(movie_id)
        if item is None:
            raise HTTPException(
                status_code=404,
                detail=ErrorDetail(
                    code="movie_not_found",
                    message=f"Movie ID {movie_id} is not present in the local catalog.",
                ).model_dump(),
            )
        return item

    @app.post("/api/recommend", response_model=RecommendResponse)
    def recommend(request: RecommendRequest) -> RecommendResponse:
        bundle = state.require_local_bundle()
        try:
            return bundle.recommend(
                seed_movie_ids=request.seed_movie_ids,
                algorithm=request.algorithm,
                novelty=request.novelty,
                diversity=request.diversity,
                k=request.k,
            )
        except KeyError as exc:
            missing_ids = exc.args[0] if exc.args else request.seed_movie_ids
            raise HTTPException(
                status_code=404,
                detail=ErrorDetail(
                    code="unknown_seed_movie_id",
                    message=f"Unknown seed movie ID(s): {missing_ids}",
                ).model_dump(),
            ) from exc

    return app


app = create_app()
