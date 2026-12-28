"""Configuration, dataset constants, and path resolution for TasteMap."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "1.0.0"

DATASET_NAME = "ml-latest-small"
DATASET_GENERATED_ON = "2018-09-26"
DATASET_LANDING_URL = "https://grouplens.org/datasets/movielens/latest/"
DATASET_SOURCE_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATASET_README_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html"
DATASET_MD5_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip.md5"

DATASET_CITATION = (
    "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: "
    "History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) "
    "5, 4: 19:1-19:19. https://doi.org/10.1145/2827872"
)

DATASET_TERMS_SUMMARY = (
    "GroupLens permits research and non-commercial use with citation and no implied "
    "University of Minnesota/GroupLens endorsement; redistribution is only permitted under "
    "the same license terms for research use. This is a development dataset (not a fixed "
    "research benchmark like MovieLens 25M). TasteMap enforces a stricter zero-redistribution "
    "policy: no MovieLens titles, ratings, IDs, tags, links, or user histories are committed, "
    "redistributed, or exposed in public aggregate artifacts."
)

EXPECTED_ARCHIVE_FILENAME = "ml-latest-small.zip"
EXPECTED_ARCHIVE_BYTES = 978_202
EXPECTED_ARCHIVE_MD5 = "31a303aabbc519bd33d025e44d6c2570"
# Pinned from verified download matching GroupLens official MD5 and byte size.
EXPECTED_ARCHIVE_SHA256: str | None = (
    "696d65a3dfceac7c45750ad32df2c259311949efec81f0f144fdfb91ebc9e436"
)

EXPECTED_ARCHIVE_PREFIX = "ml-latest-small/"
REQUIRED_DATA_FILES = (
    "ratings.csv",
    "movies.csv",
    "tags.csv",
    "links.csv",
    "README.txt",
)
MAX_EXTRACTED_BYTES = 50 * 1024 * 1024  # 50 MiB zip-bomb guard for ml-latest-small

DEFAULT_RELEVANCE_THRESHOLD = 4.0
DEFAULT_TRAIN_FRACTION = 0.8
DEFAULT_VAL_FRACTION_WITHIN_TRAIN = 0.15
DEFAULT_K_VALUES: tuple[int, ...] = (5, 10, 20, 50)
DEFAULT_BOOTSTRAP_SAMPLES = 1000
DEFAULT_SEED = 42
DEFAULT_CANDIDATE_POOL_MIN = 250
DEFAULT_CANDIDATE_POOL_MULTIPLIER = 10
NOVELTY_RERANK_SCALE = 0.6
DIVERSITY_RERANK_SCALE = 0.6
ITEM_SIM_MAX_NEIGHBORS = 200
HEAD_MAX_RANK_SHARE = 0.50
MID_MAX_RANK_SHARE = 0.80

ALGORITHMS: tuple[str, ...] = ("popularity", "item_similarity", "factorization")
PRIMARY_SLICES: tuple[str, ...] = (
    "all_warm",
    "cold_user",
    "light_user",
    "medium_user",
    "heavy_user",
    "head_item_targets",
    "mid_item_targets",
    "tail_item_targets",
)
TRADEOFF_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppPaths:
    """Resolved runtime paths, supporting environment overrides for clean-clone tests."""

    benchmark_path: Path
    raw_data_dir: Path
    cache_dir: Path
    model_dir: Path

    @classmethod
    def from_env(cls, root: Path | None = None) -> AppPaths:
        base = root or REPO_ROOT
        return cls(
            benchmark_path=Path(
                os.environ.get(
                    "TASTEMAP_BENCHMARK_PATH", str(base / "artifacts" / "benchmark.json")
                )
            ),
            raw_data_dir=Path(
                os.environ.get("TASTEMAP_DATA_DIR", str(base / "data" / "raw" / DATASET_NAME))
            ),
            cache_dir=Path(
                os.environ.get("TASTEMAP_CACHE_DIR", str(base / ".cache" / "movielens"))
            ),
            model_dir=Path(
                os.environ.get("TASTEMAP_MODEL_DIR", str(base / "data" / "local" / "model"))
            ),
        )
