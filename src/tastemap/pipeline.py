"""Reproducible build, verification, and privacy-gated artifact pipeline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tastemap import config
from tastemap.bootstrap import (
    DataIntegrityError,
    DatasetUnavailableError,
    load_validated_dataframes,
)
from tastemap.evaluation import (
    SLICE_METADATA,
    _evaluate_users_at_ks,
    build_slice_targets,
    build_split_summary_and_cold_audit,
    compute_dataset_summary,
    prepare_split,
    run_per_user_sensitivity_split,
    run_tradeoff_sweep,
    split_global_chronological_strict,
    tune_hyperparameters_chronological,
)
from tastemap.models import (
    LocalRecommenderBundle,
    build_local_bundle,
    fit_all_models,
    load_local_bundle,
    save_local_bundle,
)
from tastemap.privacy import verify_artifact_file_privacy
from tastemap.schemas import BenchmarkArtifact, BenchmarkMetricRow

PRIVACY_ATTESTATION = (
    "Contains strictly aggregate statistics and evaluation metrics only. "
    "Zero MovieLens titles, ratings, user/movie/IMDb/TMDb IDs, tags, links, "
    "or individual user histories are included."
)


def compute_run_id(
    *,
    dataset_sha256: str,
    seed: int,
    train_fraction: float,
    relevance_threshold: float,
    k_values: tuple[int, ...],
    bootstrap_samples: int,
) -> str:
    """Deterministic run identity derived from verified input hash and evaluation config."""
    payload = {
        "schema_version": config.SCHEMA_VERSION,
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "train_fraction": train_fraction,
        "relevance_threshold": relevance_threshold,
        "k_values": list(k_values),
        "bootstrap_samples": bootstrap_samples,
        "novelty_scale": config.NOVELTY_RERANK_SCALE,
        "diversity_scale": config.DIVERSITY_RERANK_SCALE,
        "item_sim_max_neighbors": config.ITEM_SIM_MAX_NEIGHBORS,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"tm-{digest[:12]}"


@dataclass(frozen=True)
class BuildResult:
    artifact: BenchmarkArtifact
    bundle: LocalRecommenderBundle
    benchmark_path: Path
    model_dir: Path


def build_artifacts(
    paths: config.AppPaths | None = None,
    *,
    seed: int = config.DEFAULT_SEED,
    train_fraction: float = config.DEFAULT_TRAIN_FRACTION,
    relevance_threshold: float = config.DEFAULT_RELEVANCE_THRESHOLD,
    k_values: tuple[int, ...] = config.DEFAULT_K_VALUES,
    bootstrap_samples: int = config.DEFAULT_BOOTSTRAP_SAMPLES,
    include_sensitivity: bool = True,
) -> BuildResult:
    """Build committed aggregate benchmark.json and gitignored local serving bundle."""
    app_paths = paths or config.AppPaths.from_env()
    movies_df, ratings_df, raw_manifest = load_validated_dataframes(app_paths.raw_data_dir)

    run_id = compute_run_id(
        dataset_sha256=raw_manifest.archive_sha256,
        seed=seed,
        train_fraction=train_fraction,
        relevance_threshold=relevance_threshold,
        k_values=k_values,
        bootstrap_samples=bootstrap_samples,
    )

    dataset_summary = compute_dataset_summary(
        movies_df,
        ratings_df,
        dataset_name=raw_manifest.dataset_name,
        source_generated_on=config.DATASET_GENERATED_ON,
        relevance_threshold=relevance_threshold,
    )

    train_df, test_df, cutoff_ts = split_global_chronological_strict(
        ratings_df, train_fraction=train_fraction
    )
    best_shrink, best_factors, validation_selection = tune_hyperparameters_chronological(
        movies_df,
        train_df,
        val_fraction=config.DEFAULT_VAL_FRACTION_WITHIN_TRAIN,
        relevance_threshold=relevance_threshold,
        seed=seed,
    )

    prepared = prepare_split(movies_df, train_df, test_df, relevance_threshold=relevance_threshold)
    eval_models = fit_all_models(
        prepared.r_pos,
        prepared.rating_counts,
        prepared.genres_list,
        item_sim_shrink=best_shrink,
        svd_factors=best_factors,
        seed=seed,
    )

    split_summary, cold_audit = build_split_summary_and_cold_audit(
        train_df,
        test_df,
        prepared,
        eval_models.tier_codes,
        cutoff_ts=cutoff_ts,
        train_fraction=train_fraction,
        relevance_threshold=relevance_threshold,
    )

    slice_targets = build_slice_targets(prepared, eval_models.tier_codes, include_cold_users=True)
    results: list[BenchmarkMetricRow] = []
    for algo in config.ALGORITHMS:
        for slice_name in config.PRIMARY_SLICES:
            results.extend(
                _evaluate_users_at_ks(
                    eval_models,
                    prepared,
                    algorithm=algo,
                    slice_name=slice_name,
                    user_targets=slice_targets.get(slice_name, []),
                    k_values=k_values,
                    n_bootstrap=bootstrap_samples,
                    seed=seed,
                )
            )

    tradeoff_k = 10 if 10 in k_values else k_values[0]
    tradeoff_sweep = run_tradeoff_sweep(
        eval_models,
        prepared,
        k=tradeoff_k,
        grid=config.TRADEOFF_GRID,
        seed=seed,
    )

    sensitivity_splits = []
    if include_sensitivity:
        sensitivity_splits.append(
            run_per_user_sensitivity_split(
                movies_df,
                ratings_df,
                item_sim_shrink=best_shrink,
                svd_factors=best_factors,
                train_fraction=train_fraction,
                relevance_threshold=relevance_threshold,
                k_values=k_values,
                n_bootstrap=bootstrap_samples,
                seed=seed,
            )
        )

    artifact = BenchmarkArtifact(
        schema_version=config.SCHEMA_VERSION,
        run_id=run_id,
        dataset_name=raw_manifest.dataset_name,
        dataset_archive_md5=raw_manifest.archive_md5,
        dataset_archive_sha256=raw_manifest.archive_sha256,
        source_landing_url=config.DATASET_LANDING_URL,
        source_citation=config.DATASET_CITATION,
        source_terms_summary=config.DATASET_TERMS_SUMMARY,
        privacy_attestation=PRIVACY_ATTESTATION,
        seed=seed,
        relevance_threshold=relevance_threshold,
        ranking_mode="binary_positive_implicit_all_train_catalog_unseen_masked",
        k_values=list(k_values),
        bootstrap_samples=bootstrap_samples,
        dataset_summary=dataset_summary,
        split_summary=split_summary,
        cold_start_audit=cold_audit,
        validation_selection=validation_selection,
        slices_metadata=list(SLICE_METADATA),
        results=results,
        tradeoff_sweep=tradeoff_sweep,
        sensitivity_splits=sensitivity_splits,
    )

    # Atomic write + privacy gate before finalizing benchmark.json.
    app_paths.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = app_paths.benchmark_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(artifact.model_dump(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    violations = verify_artifact_file_privacy(tmp_path, movies_df=movies_df)
    if violations:
        tmp_path.unlink(missing_ok=True)
        raise DataIntegrityError(f"Privacy gate failed for benchmark artifact: {violations}")
    tmp_path.replace(app_paths.benchmark_path)

    # Refit serving models on full local dataset with validation-selected hyperparameters.
    bundle = build_local_bundle(
        movies_df,
        ratings_df,
        run_id=run_id,
        dataset_name=raw_manifest.dataset_name,
        item_sim_shrink=best_shrink,
        svd_factors=best_factors,
        relevance_threshold=relevance_threshold,
        seed=seed,
    )
    save_local_bundle(bundle, app_paths.model_dir)

    return BuildResult(
        artifact=artifact,
        bundle=bundle,
        benchmark_path=app_paths.benchmark_path,
        model_dir=app_paths.model_dir,
    )


def load_verified_benchmark(path: Path) -> BenchmarkArtifact:
    """Load and strictly validate benchmark.json; fail visibly on missing or corrupt files."""
    if not path.is_file():
        raise DatasetUnavailableError(
            f"Benchmark artifact not found at {path.name}. Run `tastemap build`."
        )
    try:
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DataIntegrityError(f"Corrupt benchmark JSON: {exc}") from exc

    try:
        artifact = BenchmarkArtifact.model_validate(raw_payload)
    except Exception as exc:
        raise DataIntegrityError(f"Benchmark artifact failed schema validation: {exc}") from exc

    if artifact.schema_version != config.SCHEMA_VERSION:
        raise DataIntegrityError(
            f"Unsupported benchmark schema version: {artifact.schema_version} "
            f"(expected {config.SCHEMA_VERSION})"
        )
    if not artifact.results:
        raise DataIntegrityError("Benchmark artifact contains zero result rows")
    privacy_violations = verify_artifact_file_privacy(path, movies_df=None)
    if privacy_violations:
        raise DataIntegrityError(f"Benchmark artifact failed privacy check: {privacy_violations}")
    return artifact


def verify_workspace_artifacts(
    paths: config.AppPaths | None = None,
    *,
    strict_full: bool = False,
) -> dict[str, object]:
    """Verify benchmark artifact and, when present or strict_full, raw cache and local model."""
    app_paths = paths or config.AppPaths.from_env()
    artifact = load_verified_benchmark(app_paths.benchmark_path)
    report: dict[str, object] = {
        "benchmark_ok": True,
        "run_id": artifact.run_id,
        "dataset_name": artifact.dataset_name,
        "n_result_rows": len(artifact.results),
        "n_tradeoff_points": len(artifact.tradeoff_sweep),
        "local_model_ok": False,
        "raw_data_ok": False,
        "privacy_violations": [],
    }

    movies_df = None
    if app_paths.raw_data_dir.exists() or strict_full:
        movies_df, _, raw_manifest = load_validated_dataframes(app_paths.raw_data_dir)
        report["raw_data_ok"] = True
        report["raw_n_ratings"] = raw_manifest.n_ratings

    violations = verify_artifact_file_privacy(app_paths.benchmark_path, movies_df=movies_df)
    report["privacy_violations"] = violations
    if violations:
        raise DataIntegrityError(f"Privacy violations in benchmark.json: {violations}")

    if app_paths.model_dir.exists() or strict_full:
        bundle = load_local_bundle(app_paths.model_dir)
        if bundle.run_id != artifact.run_id:
            raise DataIntegrityError(
                f"Run ID mismatch between benchmark ({artifact.run_id}) "
                f"and local model ({bundle.run_id})"
            )
        report["local_model_ok"] = True
        report["catalog_movie_count"] = bundle.catalog_movie_count

    return report
