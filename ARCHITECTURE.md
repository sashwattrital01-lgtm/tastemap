# TasteMap architecture

A verified intake cache feeds quality checks, a reproducible analysis and compact versioned evidence. The service validates requests and exposes the same results to the interactive client and exports. Keep source fetches out of serving and clean-clone tests. Fail visibly for corrupt artifacts, invalid inputs and unavailable local sources. Avoid retaining user data.

## Implemented data flow

```text
Official GroupLens zip (TLS via certifi; explicit CLI `tastemap bootstrap` only)
        |
        v  (size + MD5 + SHA-256 verification; safe zip extraction; CSV schema/range/FK checks)
data/raw/ml-latest-small/ + manifest.json   [gitignored]
        |
        v  (`tastemap build` — zero network fetches)
   +----+---------------------------------------------+
   |                                                  |
   v                                                  v
Offline Evaluation Pipeline                    Local Serving Refit
- global_chronological_strict (80/20)          - same algorithms & MMR reranker
- inner chronological val (last 15% of train)  - hyperparameters from inner val
- per_user_chronological sensitivity (80/20)   - fit on full local dataset
- 1,000-sample user bootstrap CIs              - catalog + sparse CSR + SVD factors
- privacy gate (zero titles/IDs/paths)         - SHA-256 manifest verification
   |                                                  |
   v                                                  v
artifacts/benchmark.json  [committed]          data/local/model/  [gitignored]
   |                                                  |
   +--------------------+-----------------------------+
                        |
                        v
             FastAPI service (`tastemap.service:app`)
             - `benchmark_only` mode (clean clone): benchmark, compare, slices, tradeoff, meta, algorithms, controls
             - `full` local mode: adds movie search, genres, movie lookup, and stateless seed recommendations
```

## Modules

| Path | Responsibility |
|---|---|
| `src/tastemap/config.py` | Dataset URLs, citation/terms, pinned size/MD5/SHA-256, hyperparameters, rerank scales, `AppPaths.from_env()`. |
| `src/tastemap/bootstrap.py` | TLS-verified download (`certifi`), archive digest checks, zip-slip/backslash/symlink/zip-bomb guards, CSV validation, SHA-256 manifest verification. |
| `src/tastemap/schemas.py` | Strict Pydantic v2 schemas (`extra="forbid"` on aggregate artifact and request bodies) for artifacts and HTTP responses. |
| `src/tastemap/models.py` | Shared implementations of `popularity`, sparse shrunk cosine `item_similarity` (top-200 neighbors), deterministic exact/truncated `PureSVD` `factorization` (sign-canonicalized), `rerank_candidates()` MMR formula, and local bundle save/load with SHA-256 verification. |
| `src/tastemap/evaluation.py` | Strict global chronological split, inner validation tuning, per-user chronological sensitivity split, Recall/NDCG/HitRate/Precision/Coverage/Novelty/ILD/Tier shares, user-level bootstrap CIs, cold-start audit, tradeoff sweep, aggregate dataset summary. |
| `src/tastemap/privacy.py` | Zero-redistribution scanner rejecting forbidden JSON keys, CSV header signatures, local home paths, and exact MovieLens `"Title (Year)"` strings. |
| `src/tastemap/pipeline.py` | Orchestrates deterministic `run_id`, atomic privacy-gated `artifacts/benchmark.json` write, full local refit, and `verify_workspace_artifacts()`. |
| `src/tastemap/service.py` | FastAPI app factory `create_app(paths)` with zero network fetches, localhost CORS defaults, structured `ErrorDetail` responses, and stateless serving. |
| `src/tastemap/cli.py` | `tastemap` CLI: `bootstrap`, `build`, `verify [--strict-full]`, `status`, `serve`. |

## Consistent algorithm and re-ranking contract

Offline evaluation and live `POST /api/recommend` invoke the exact same `FittedModels.score_profile()` and `rerank_candidates()`:

- **`popularity`:** `pos_count + 1e-6 * rating_count` (deterministic tie-break).
- **`item_similarity`:** `C_ij / (sqrt(n_i * n_j) + shrink)` on binary positives (`rating >= 4.0`), zero diagonal, top-200 neighbors per row, stored as sparse CSR.
- **`factorization`:** Deterministic PureSVD on the binary positive matrix (`np.linalg.svd` when `min(n_users, n_items) <= 1500` to avoid ARPACK nondeterminism; `scipy.sparse.linalg.svds(..., tol=1e-10)` above), sign-canonicalized per column. Users and seeds fold into the same latent vector space (`weights @ V[indices] @ V.T`).
- **Novelty & diversity MMR re-ranking:** Over top `max(250, 10 * k)` candidates by raw score (excluding train-seen items offline and seed movies online), min-max normalize base scores to `[0, 1]` and use fit-time normalized self-information novelty (`-log2 p(i)`):

  ```text
  w_n = 0.6 * novelty
  w_d = 0.6 * diversity
  diversity_penalty(i) = w_d * max_{j in selected} genre_jaccard(i, j)
  final_score(i) = (1 - w_n) * base_score(i) + w_n * novelty_score(i) - diversity_penalty(i)
  ```

  When `novelty == 0` and `diversity == 0`, exact top-K raw ranking order is preserved with `diversity_penalty = 0` and `final_score = base_score`.

## Environment overrides

| Variable | Default | Purpose |
|---|---|---|
| `TASTEMAP_BENCHMARK_PATH` | `artifacts/benchmark.json` | Aggregate benchmark JSON path |
| `TASTEMAP_DATA_DIR` | `data/raw/ml-latest-small` | Local extracted MovieLens CSV directory |
| `TASTEMAP_CACHE_DIR` | `.cache/movielens` | Local downloaded zip cache |
| `TASTEMAP_MODEL_DIR` | `data/local/model` | Local fitted serving bundle directory |
| `TASTEMAP_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | Allowed browser origins (no credentials) |

## Failure behavior

- **Clean clone (no local model dir):** `/api/health` returns `200` with `mode = "benchmark_only"`; all benchmark, slice, comparison, tradeoff, meta, algorithms, and controls endpoints work offline. Interactive movie/recommend endpoints return `503` with `detail.code = "local_model_unavailable"` and remediation command.
- **Corrupt or missing `artifacts/benchmark.json`:** `/api/health` returns `503` (`status = "degraded"`, `benchmark_ready = false`); benchmark endpoints return `503` (`benchmark_corrupt` or `benchmark_unavailable`).
- **Corrupt `data/local/model/` (missing file, bad JSON, SHA-256 mismatch, shape mismatch):** Never silently degrades to `benchmark_only`. `/api/health` returns `503` (`status = "degraded"`); interactive endpoints return `503` (`detail.code = "local_model_corrupt"`).
- **Invalid inputs:** Unknown slice or non-precomputed `k` returns `422`. Unknown `movie_id` or `seed_movie_ids` returns `404`. Extra fields or out-of-range `novelty`/`diversity`/`k` on `POST /api/recommend` return `422`.
- **All-cold seeds:** Succeeds with `200`, `used_popularity_fallback = true`, `cold_seed_ids` populated, and `reason = "popular_baseline"`.
- **Zero retention:** No user histories, seed queries, or request payloads are written to disk.

## Test gates

- `tests/test_bootstrap.py`: Archive digest checks, traversal/backslash/symlink/zip-bomb guards, CSV integrity rules, manifest tampering.
- `tests/test_evaluation_and_models.py`: Strict split separation, exact hand-checked Recall/NDCG/HitRate/Precision, MMR formula identity and monotonicity, offline/online consistency, cold seeds, duplicate-seed deduplication, byte-for-byte pipeline determinism.
- `tests/test_api_and_privacy.py`: Clean-clone `benchmark_only` mode with network blocked, full local synthetic mode, corrupt artifact visible failures, privacy scanner assertions, real committed `artifacts/benchmark.json` validation against all 9,742 local MovieLens titles (when present) and trade-off monotonicity guard, plus real local full-mode smoke check (skipped in clean clones).
- Lint & format gates: `uv run ruff check .` and `uv run ruff format --check .`.

## Product runtime

The production entry point serve.py mounts the Vite build after the API routes. The client cancels outdated requests, shows failures with a retry action and derives its downloadable tables from the response. Browser tests use a temporary loopback service. The container uses a separate Node build stage and runs the Python application as a non-root user.
