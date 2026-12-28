"""Command-line interface for TasteMap bootstrap, build, verify, status, and serving."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from tastemap import config
from tastemap.bootstrap import (
    DataIntegrityError,
    DatasetUnavailableError,
    bootstrap_dataset,
    verify_cached_dataset,
)
from tastemap.models import load_local_bundle
from tastemap.pipeline import (
    build_artifacts,
    load_verified_benchmark,
    verify_workspace_artifacts,
)


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    paths = config.AppPaths.from_env()
    local_zip = Path(args.local_zip) if args.local_zip else None
    manifest = bootstrap_dataset(paths, local_zip=local_zip, force=args.force)
    print(
        json.dumps(
            {
                "status": "ok",
                "dataset_name": manifest.dataset_name,
                "archive_bytes": manifest.archive_bytes,
                "archive_md5": manifest.archive_md5,
                "archive_sha256": manifest.archive_sha256,
                "n_movies": manifest.n_movies,
                "n_ratings": manifest.n_ratings,
                "n_users": manifest.n_users,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    paths = config.AppPaths.from_env()
    result = build_artifacts(
        paths,
        seed=args.seed,
        bootstrap_samples=args.bootstrap_samples,
        include_sensitivity=not args.no_sensitivity,
    )
    art = result.artifact
    print(
        json.dumps(
            {
                "status": "ok",
                "run_id": art.run_id,
                "dataset_name": art.dataset_name,
                "benchmark_artifact": "artifacts/benchmark.json",
                "n_result_rows": len(art.results),
                "n_tradeoff_points": len(art.tradeoff_sweep),
                "n_sensitivity_splits": len(art.sensitivity_splits),
                "catalog_movie_count": result.bundle.catalog_movie_count,
                "local_model_ready": True,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    paths = config.AppPaths.from_env()
    report = verify_workspace_artifacts(paths, strict_full=args.strict_full)
    print(json.dumps({"status": "ok", **report}, indent=2, sort_keys=True))
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    paths = config.AppPaths.from_env()
    status: dict[str, object] = {
        "schema_version": config.SCHEMA_VERSION,
        "dataset_name": config.DATASET_NAME,
        "raw_data_ready": False,
        "local_model_ready": False,
        "benchmark_ready": False,
        "mode": "unavailable",
    }
    try:
        raw_manifest = verify_cached_dataset(paths.raw_data_dir)
        status["raw_data_ready"] = True
        status["raw_n_ratings"] = raw_manifest.n_ratings
    except (DatasetUnavailableError, DataIntegrityError) as exc:
        status["raw_data_error"] = str(exc)

    try:
        bench = load_verified_benchmark(paths.benchmark_path)
        status["benchmark_ready"] = True
        status["run_id"] = bench.run_id
    except (DatasetUnavailableError, DataIntegrityError) as exc:
        status["benchmark_error"] = str(exc)

    try:
        bundle = load_local_bundle(paths.model_dir)
        status["local_model_ready"] = True
        status["catalog_movie_count"] = bundle.catalog_movie_count
    except DatasetUnavailableError:
        pass
    except DataIntegrityError as exc:
        status["local_model_error"] = str(exc)

    if status["benchmark_ready"] and status["local_model_ready"]:
        status["mode"] = "full"
    elif status["benchmark_ready"]:
        status["mode"] = "benchmark_only"

    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run("tastemap.service:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tastemap",
        description="TasteMap MovieLens analytical backend and local recommender CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Download or verify local MovieLens ml-latest-small.")
    p_boot.add_argument("--force", action="store_true", help="Re-download and re-extract archive.")
    p_boot.add_argument(
        "--local-zip",
        type=str,
        default=None,
        help="Verify and extract from a local ml-latest-small.zip path.",
    )
    p_boot.set_defaults(func=_cmd_bootstrap)

    p_build = sub.add_parser(
        "build", help="Generate aggregate benchmark.json and local-only serving model."
    )
    p_build.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p_build.add_argument("--bootstrap-samples", type=int, default=config.DEFAULT_BOOTSTRAP_SAMPLES)
    p_build.add_argument(
        "--no-sensitivity",
        action="store_true",
        help="Skip supplementary per-user chronological sensitivity split.",
    )
    p_build.set_defaults(func=_cmd_build)

    p_verify = sub.add_parser(
        "verify", help="Verify benchmark integrity, privacy invariants, and optional local bundle."
    )
    p_verify.add_argument(
        "--strict-full",
        action="store_true",
        help="Fail unless verified raw dataset and local serving model are also present.",
    )
    p_verify.set_defaults(func=_cmd_verify)

    p_status = sub.add_parser("status", help="Inspect readiness of benchmark and local data.")
    p_status.set_defaults(func=_cmd_status)

    p_serve = sub.add_parser("serve", help="Run the FastAPI service locally.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = int(args.func(args))
    except (DatasetUnavailableError, DataIntegrityError, ValueError, RuntimeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(code)


if __name__ == "__main__":
    main()
