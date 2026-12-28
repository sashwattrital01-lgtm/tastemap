# TasteMap

Build a movie recommender from the official MovieLens 25M (or smaller official MovieLens if needed) with chronological holdout, popularity and item similarity baselines vs factorization, Recall/NDCG@K, coverage and cold-start audit. Allow selection of real movie seeds, algorithm, novelty/diversity and k with ranked evidence. The small MovieLens release permits research redistribution under the same terms. TasteMap chooses a stricter aggregate-only release. Publish zero source records including titles, ratings and IDs. Provide a verified local bootstrap and a usable offline aggregate benchmark with algorithm comparison in a clean clone. Keep the full interactive recommender working with local data.

## Ownership and acceptance

One writer owns the analytics branch. Record sources and their reuse conditions, cohort and units, evaluation, file paths, API fields, run identity, test commands, limitations and handoff below. Verify real source access and terms before use. Keep credentials, raw downloads, agent notes, local paths and user uploads out of Git. Use a Python 3.11 uv lock, deterministic artifacts, offline tests and typed FastAPI. The lead independently checks the analytical results and builds the web interface, screenshots, deployment and release after acceptance.

## Sources and terms

- **Dataset chosen:** Official GroupLens MovieLens `ml-latest-small` (generated `2018-09-26`; chosen over `ml-25m` for compact deterministic local bootstrap and fast reproducible evaluation).
- **Landing page:** `https://grouplens.org/datasets/movielens/latest/`
- **Archive URL:** `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip`
- **README URL:** `https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html`
- **Official MD5 URL:** `https://files.grouplens.org/datasets/movielens/ml-latest-small.zip.md5`
- **Pinned archive integrity:** `978,202` bytes; MD5 `31a303aabbc519bd33d025e44d6c2570`; SHA-256 `696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436`.
- **Citation:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1-19:19. `https://doi.org/10.1145/2827872`
- **Reuse terms (verified from official archive README):** Research and non-commercial use only; acknowledge citation; do not imply University of Minnesota or GroupLens endorsement; no warranty; GroupLens permits redistribution only under the same license terms for research use. The README notes `ml-latest-small` is a *development* dataset rather than a fixed shared research benchmark dataset.
- **TasteMap zero-redistribution policy:** Stricter than GroupLens's same-license clause — zero MovieLens titles, ratings, user/movie/IMDb/TMDb IDs, tags, links, or individual user histories are committed to Git, included in `artifacts/benchmark.json`, or documented in repository files. Raw downloads (`data/raw/`, `.cache/`) and local serving models (`data/local/`) are gitignored.

## Cohort, units, and run identity

- **Run ID:** `tm-4a4361f2b683` (`schema_version = "1.0.0"`, `seed = 42`, `bootstrap_samples = 1000`).
- **Cohort:** `100,836` ratings from `610` users across `9,742` catalog movies (`9,724` rated, `18` unrated), spanning `1996-03-29T18:36:55Z` to `2018-09-24T14:27:30Z`.
- **Units:** One rating event = `(user, movie, 0.5-5.0 star rating, UTC epoch second)`. Implicit positive relevance threshold = `rating >= 4.0` (`48,580` positives, `48.18%` positive rate). Mean rating `3.5016`, std `1.0425`, matrix sparsity `98.30%`, item popularity Gini `0.7163`, top 10% rated movies capture `60.05%` of all ratings.
- **Ranking units:** Metrics computed per evaluated user, then macro-averaged across users in each slice with 1,000-sample user-level nonparametric percentile 95% bootstrap CIs. Catalog coverage denominator = `n_train_items` (`7,867` in primary split, `8,230` in sensitivity split). Self-information novelty unit = bits (`-log2((pos_count + 1) / (n_users_fit + 2))`). Diversity = mean pairwise genre Jaccard distance (`1 - J(i, j)`).

## Evaluation protocol and actual results

### Primary split: `global_chronological_strict` (80/20)

- **Boundary:** `cutoff_timestamp_utc = 2016-03-22T08:26:02Z` (`train_max = 2016-03-22T08:26:02Z` `<` `test_min = 2016-03-22T08:26:11Z`, `strict_time_separation = true`).
- **Counts:** Train `80,668` events (`39,254` positives, `522` users, `7,867` items: `398` head / `981` mid / `3,847` tail positive items). Test `20,168` events (`9,326` positives, `116` eval users, `5,651` items).
- **Cold-start audit:** `88 / 116` eval users (`75.86%`) are cold users accounting for `89.64%` of positive test events; `1,857 / 5,651` test items (`32.86%`) are cold items accounting for `13.76%` of positive test events (`warm_item_recall_ceiling = 0.862428`). Unseen items remain in Recall/NDCG denominators.
- **Inner chronological validation (last 15% of train; zero test leakage):**
  - `popularity`: val NDCG@10 `0.1126`, Recall@10 `0.0190` (`train_positive_count`)
  - `item_similarity`: val NDCG@10 `0.1457`, Recall@10 `0.0255` (`shrink = 50.0`, `max_neighbors = 200`)
  - `factorization`: val NDCG@10 `0.1694`, Recall@10 `0.0352` (`pure_svd_binary`, `n_factors = 16`)

| Slice (`k = 10`) | Algorithm | `n_users` | Recall@10 [95% CI] | NDCG@10 [95% CI] | Coverage | Novelty (bits) | Diversity | Fallback |
|---|---|---:|---|---|---|---|---|---|
| `all_warm` | `popularity` | 28 | 0.0384 [0.0097, 0.0797] | 0.0969 [0.0282, 0.1790] | 0.0090 | 2.04 | 0.794 | 1.00 |
| `all_warm` | `item_similarity` | 28 | 0.0399 [0.0117, 0.0759] | 0.1120 [0.0426, 0.1967] | 0.0107 | 2.30 | 0.788 | 0.00 |
| `all_warm` | `factorization` | 28 | 0.0350 [0.0135, 0.0628] | 0.0969 [0.0440, 0.1578] | 0.0202 | 3.01 | 0.775 | 0.00 |
| `cold_user` | all 3 | 88 | 0.0756 | 0.4091 | 0.0013 | 1.59 | 0.811 | 1.00 |

At `k = 20` (`all_warm`, `n = 28`): `factorization` reaches Recall@20 `0.0781` / HitRate@20 `0.5000` / Coverage `0.0353`, vs `item_similarity` (`0.0669` / `0.4286` / `0.0177`) and `popularity` (`0.0548` / `0.3571` / `0.0153`).

### Novelty/diversity re-ranking sweep (`factorization`, `all_warm`, `k = 10`)

- `novelty = 0.0, diversity = 0.0`: R@10 `0.0350`, NDCG@10 `0.0969`, cov `0.0202`, novelty `3.01` bits, diversity `0.775`, tail share `0.000`.
- `novelty = 0.0, diversity = 1.0`: R@10 `0.0329`, NDCG@10 `0.0885`, cov `0.0196`, novelty `3.09` bits, diversity `0.866`, tail share `0.018`.
- `novelty = 0.5, diversity = 0.0`: R@10 `0.0402`, NDCG@10 `0.0991`, cov `0.0216`, novelty `3.16` bits, diversity `0.769`, tail share `0.004`.
- `novelty = 1.0, diversity = 0.0`: R@10 `0.0291`, NDCG@10 `0.0693`, cov `0.0280`, novelty `5.33` bits, diversity `0.788`, tail share `0.468`.
- `novelty = 1.0, diversity = 1.0`: R@10 `0.0172`, NDCG@10 `0.0559`, cov `0.0264`, novelty `5.36` bits, diversity `0.937`, tail share `0.346`.

### Supplementary sensitivity split: `per_user_chronological` (80/20 per user)

Not globally time-separated across users (provided strictly to compare algorithms with a larger warm cohort, `n = 592`, `warm_item_recall_ceiling = 0.9341`):

| Algorithm (`k = 10`, `all_warm`) | `n_users` | Recall@10 [95% CI] | NDCG@10 [95% CI] | Coverage | Novelty (bits) | Diversity |
|---|---:|---|---|---|---|---|
| `popularity` | 592 | 0.0492 [0.0413, 0.0573] | 0.0799 [0.0684, 0.0915] | 0.0109 | 1.94 | 0.780 |
| `item_similarity` | 592 | 0.0714 [0.0620, 0.0814] | 0.1027 [0.0897, 0.1153] | 0.0175 | 2.16 | 0.787 |
| `factorization` | 592 | 0.0876 [0.0758, 0.1008] | 0.1156 [0.1024, 0.1303] | 0.0482 | 2.71 | 0.780 |

## Repository file paths

- **Committed:** `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `CONTEXT.md`, `ARCHITECTURE.md`, `README.md`, `artifacts/benchmark.json`, `src/tastemap/{__init__,bootstrap,cli,config,evaluation,models,pipeline,privacy,schemas,service}.py`, `tests/{__init__,test_api_and_privacy,test_bootstrap,test_evaluation_and_models}.py`.
- **Local-only (gitignored):** `.cache/movielens/ml-latest-small.zip`, `data/raw/ml-latest-small/`, `data/local/model/`, `.venv/`, `.ai/`. Agent support docs (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `QWEN.md`, `knowledge.md`) remain local and uncommitted.

## API fields and endpoints

- `GET /api/health` -> `HealthResponse` (`status`, `mode`: `"full" | "benchmark_only"`, `local_model_ready`, `benchmark_ready`, `schema_version`, `run_id`, `error`). Returns `503` when degraded.
- `GET /api/meta` -> `MetaResponse` (`mode`, `bootstrap_required`, `run_id`, source citation/terms, `algorithms`, `splits`, `slices`, `k_values`, `catalog_movie_count`, `bootstrap_command`).
- `GET /api/algorithms` -> `AlgorithmsResponse` (algorithm metadata, validation-selected params, cold-start behavior, `uses_seeds`).
- `GET /api/controls` -> `ControlsResponse` (ranges/defaults for `k`, `novelty`, `diversity`, `max_seed_movies`, `tradeoff_grid`, `rerank_formula`).
- `GET /api/benchmark` -> `BenchmarkArtifact` (strictly aggregate; zero source records).
- `GET /api/benchmark/slices?split=...` -> `SlicesResponse` (slice descriptions, basis, `n_users`).
- `GET /api/benchmark/compare?slice=all_warm&k=10&baseline=popularity&split=global_chronological_strict` -> `BenchmarkCompareResponse` (exact deltas, relative %, CIs, `winners`).
- `GET /api/benchmark/tradeoff?k=10&algorithm=factorization` -> `TradeoffResponse`.
- Local-only (`503 local_model_unavailable` in clean clone; `503 local_model_corrupt` if tampered):
  - `GET /api/movies/genres` -> `GenresResponse`.
  - `GET /api/movies/search?q=...&genre=...&limit=20` -> `MovieSearchResponse`.
  - `GET /api/movies/{movie_id}` -> `MovieCatalogItem`.
  - `POST /api/recommend` (`seed_movie_ids`, `algorithm`, `novelty`, `diversity`, `k`; `extra="forbid"`) -> `RecommendResponse` (`seeds`, ranked `recommendations` with `reason`, `base_score`, `novelty_bits`, `novelty_score`, `diversity_penalty`, `final_score`, `shared_genres`, `matched_seeds`, plus `slate_summary`).

## Test commands

```powershell
uv sync --frozen
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run tastemap verify --strict-full   # full local mode
uv run tastemap verify                 # clean-clone benchmark-only mode
```

## Limitations

1. `ml-latest-small` is a development snapshot (610 users), not a fixed benchmark release such as MovieLens 25M; treat numbers as educational/exploratory comparisons.
2. Most users complete rating in a short session (median span ~78 minutes), so the strict global chronological holdout leaves only `28` warm eval users (`light/medium/heavy` tertiles have `9/9/10` users) and wide overlapping 95% CIs. Do not overclaim point-estimate rank differences on `all_warm` global split.
3. The `per_user_chronological` sensitivity split gives tighter CIs (`n = 592`) and shows clear `factorization > item_similarity > popularity` separation, but mixes calendar eras across users and is not a global deployment forecast.
4. Implicit binary conversion (`rating >= 4.0`) discards negative-rating intensity (`0.5` vs `3.5`) and watch-order causality beyond timestamps; unrated/unseen items cannot be retrieved by train-only collaborative models.
5. `diversity_at_k` measures genre Jaccard distance only (coarse metadata); MovieLens genres omit tone, pacing, director, and plot.
6. Local serving models are refit on 100% of the local dataset using validation-selected hyperparameters (`fit_scope = "full_local_dataset"`); offline benchmark metrics always come strictly from held-out chronological evaluation.
7. Zero user-data retention: `/api/recommend` is stateless and does not persist seed selections. No demographic, fairness, or online A/B evaluation is included.

## Handoff

Analytics core, verified real artifacts (`run_id = tm-4a4361f2b683`), local serving bundle (`9,742` catalog movies), typed FastAPI service (both `benchmark_only` and `full` modes), CLI, and offline tests are complete and verified on `feat/analytics`. Local raw cache and model bundle are left ready for lead verification and UI testing. UI, screenshots, CI, deployment, and publication remain owned by the lead.

## Product handoff · December 2026

The lead integrated the interactive client in web/ after independent checks of the analytical branch. Browser tests exercise the built client on desktop and phone against FastAPI. Use README.md for Docker, exports and startup. This supersedes preliminary notes assigning the interface to a future owner.
