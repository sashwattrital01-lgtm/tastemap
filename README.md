# TasteMap

Analytical backend and FastAPI service for movie recommendation benchmarking (`popularity`, sparse shrunk-cosine `item_similarity`, and deterministic PureSVD `factorization`) backed by locally bootstrapped official MovieLens `ml-latest-small` data.

**Zero-redistribution guarantee:** Git contains **no** MovieLens ratings, titles, source IDs, tags, links, or user histories. Clean clones include only the strictly aggregate offline benchmark (`artifacts/benchmark.json`) and run immediately in `benchmark_only` mode. Full interactive movie search and seed-based recommendation activate automatically after running the local bootstrap commands.

## Quick start (Python 3.11 + `uv`)

### Clean-clone benchmark-only mode (no downloads)

```powershell
uv sync --frozen
uv run tastemap status
uv run tastemap verify
uv run tastemap serve --host 127.0.0.1 --port 8000
```

### Full local interactive mode (downloads official MovieLens locally)

```powershell
uv sync --frozen
uv run tastemap bootstrap          # downloads & verifies ml-latest-small.zip (gitignored)
uv run tastemap build              # rebuilds artifacts/benchmark.json + data/local/model/
uv run tastemap verify --strict-full
uv run tastemap serve --host 127.0.0.1 --port 8000
```

Or bootstrap from an already-downloaded official archive:

```powershell
uv run tastemap bootstrap --local-zip path\to\ml-latest-small.zip
```

## CLI commands

| Command | Description |
|---|---|
| `tastemap bootstrap [--force] [--local-zip PATH]` | Download (with strict TLS via `certifi`) and verify `ml-latest-small.zip` by byte size, MD5, and SHA-256; safely extract and validate CSV schemas, ranges, uniqueness, and foreign keys. |
| `tastemap build [--seed INT] [--bootstrap-samples INT] [--no-sensitivity]` | Run strict chronological evaluation, inner validation tuning, tradeoff sweep, sensitivity split, privacy scan, deterministic `artifacts/benchmark.json` write, and full local serving model refit. |
| `tastemap verify [--strict-full]` | Verify benchmark schema, privacy invariants, and (when present or with `--strict-full`) raw CSV hashes and local model manifest/run ID alignment. |
| `tastemap status` | Print JSON readiness status (`full`, `benchmark_only`, or `unavailable`). |
| `tastemap serve [--host 127.0.0.1] [--port 8000] [--reload]` | Launch the typed FastAPI server (zero network fetches while serving). |

## API endpoints and example requests

### Benchmark & metadata (available in both modes)

```http
GET /api/health
GET /api/meta
GET /api/algorithms
GET /api/controls
GET /api/benchmark
GET /api/benchmark/slices?split=global_chronological_strict
GET /api/benchmark/compare?slice=all_warm&k=10&baseline=popularity&split=global_chronological_strict
GET /api/benchmark/compare?slice=all_warm&k=10&baseline=popularity&split=per_user_chronological
GET /api/benchmark/tradeoff?k=10&algorithm=factorization
```

Allowed `slice` values: `all_warm`, `cold_user`, `light_user`, `medium_user`, `heavy_user`, `head_item_targets`, `mid_item_targets`, `tail_item_targets`.
Allowed `k` values (benchmark): `5`, `10`, `20`, `50` (tradeoff sweep: `10`).
Allowed `baseline` / `algorithm` values: `popularity`, `item_similarity`, `factorization`.
Allowed `split` values: `global_chronological_strict` (primary, zero future leakage), `per_user_chronological` (supplementary sensitivity check).

### Interactive local recommender (`full` mode; returns `503 local_model_unavailable` in clean clone)

```http
GET /api/movies/genres
GET /api/movies/search?q=example&genre=Drama&limit=20
GET /api/movies/<movie_id>
POST /api/recommend
Content-Type: application/json

{
  "seed_movie_ids": [1, 2],
  "algorithm": "factorization",
  "novelty": 0.25,
  "diversity": 0.4,
  "k": 10
}
```

`/api/recommend` rejects unknown keys (`extra="forbid"`), requires `1..20` seed IDs (duplicates deduplicated preserving order), `novelty` and `diversity` in `[0.0, 1.0]`, and `k` in `[1, 50]`. Unknown seed IDs return `404`. Cold seeds (zero positive ratings) are surfaced in `slate_summary.cold_seed_ids`; if all seeds are cold, the service falls back to popularity with `used_popularity_fallback: true`.

## Verified benchmark snapshot (`run_id = tm-4a4361f2b683`)

- **Dataset:** Official MovieLens `ml-latest-small` (`100,836` ratings, `610` users, `9,742` catalog movies, `1996-03-29` to `2018-09-24`; positive threshold `rating >= 4.0`).
- **Primary strict global chronological 80/20 split** (`cutoff = 2016-03-22T08:26:02Z`, `88` cold eval users = `89.64%` of positive test events, `28` warm eval users, `warm_item_recall_ceiling = 0.8624`):
  - `popularity`: R@10 `0.0384`, NDCG@10 `0.0969`, coverage `0.0090`, novelty `2.04` bits, diversity `0.794`
  - `item_similarity` (`shrink = 50`): R@10 `0.0399`, NDCG@10 `0.1120`, coverage `0.0107`, novelty `2.30` bits, diversity `0.788`
  - `factorization` (`pure_svd_binary`, `n_factors = 16`): R@10 `0.0350`, NDCG@10 `0.0969`, coverage `0.0202`, novelty `3.01` bits, diversity `0.775`
  - `cold_user` (`n = 88`, all 3 algorithms fall back `100%` to popularity): R@10 `0.0756`, NDCG@10 `0.4091`
- **Trade-off sweep (`factorization`, `all_warm`, `k = 10`):** Raising `diversity` from `0.0` to `1.0` lifts intra-list genre diversity `0.775 -> 0.866` (NDCG `0.0969 -> 0.0885`). Raising `novelty` from `0.0` to `1.0` lifts novelty `3.01 -> 5.33` bits and tail share `0.0% -> 46.8%` (NDCG `0.0969 -> 0.0693`).
- **Supplementary `per_user_chronological` 80/20 sensitivity check** (`n = 592`, not globally time-separated):
  - `popularity`: R@10 `0.0492 [0.0413, 0.0573]`, NDCG@10 `0.0799 [0.0684, 0.0915]`
  - `item_similarity`: R@10 `0.0714 [0.0620, 0.0814]`, NDCG@10 `0.1027 [0.0897, 0.1153]`
  - `factorization`: R@10 `0.0876 [0.0758, 0.1008]`, NDCG@10 `0.1156 [0.1024, 0.1303]`

See [CONTEXT.md](CONTEXT.md) for full cohort details, limitations, and terms, and [ARCHITECTURE.md](ARCHITECTURE.md) for formulas and failure behavior.

## Source & license

Data source: GroupLens Research MovieLens `ml-latest-small` (`https://grouplens.org/datasets/movielens/latest/`). Cite: Harper & Konstan (2015), *ACM TiiS* 5(4), `https://doi.org/10.1145/2827872`. Research and non-commercial use only; no implied endorsement by the University of Minnesota or GroupLens. TasteMap enforces a strict zero-redistribution policy for all source records.

## Verification

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run tastemap verify --strict-full
```
