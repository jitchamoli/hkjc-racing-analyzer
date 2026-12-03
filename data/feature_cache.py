"""On-disk feature cache for repeated backtest runs.

Backtest re-runs the same race history under different model/calibrator
versions, but the FEATURES for each (race_date, race_number, horse_name)
are deterministic given the schema and the historical DB state. Caching
them to disk shaves ~5-7s off every repeated backtest.

Cache key encodes:
  - NUM_FEATURES (schema width)         — schema change → new file
  - data-signature hash                 — bumps on:
      * row count change (new meetings)
      * MAX(race_date) change (auto-learn ingests latest meeting)
      * sum(rating_change) change (backfill_from_renavon)
      * sum(length(sectional_times)) change (sectional backfill)
The cache file is written to:
  tracking_data/cache/features_v{NUM_FEATURES}_{sig8}.npz

(2026-05-17) Replaced the pure `n{rows}` key after audit flagged that
re-ingestion of an existing date and rating_change/sectional backfills
all leave row count unchanged while changing the features themselves.

Opt-in via `backtest_use_feature_cache(True)`. Default OFF so live
prediction paths (race-day) are never touched.

NOT a general-purpose cache. Only valid for backtest semantics where:
  - features depend only on prior-race data (no leakage)
  - DB is read-only for the duration of the backtest
  - the same race_results rows produce identical features
"""
import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

import config
from ml.feature_schema import NUM_FEATURES

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).parent.parent / "tracking_data" / "cache"

# Module-level state. Off by default. Backtest flips it on.
_ENABLED: bool = False
_CACHE: Dict[Tuple[str, int, str], np.ndarray] = {}
_CACHE_PATH: Optional[Path] = None
_DIRTY: bool = False  # True if any new entries since last save
_CACHE_SOURCE_TABLES = ("race_results", "renavon_horses")
_CACHE_ALGORITHM_VERSION = 2


def _db_signature() -> str:
    """Hash the complete feature-source tables; fail if they cannot be read."""
    digest = hashlib.sha256()
    digest.update(f"feature-cache-v{_CACHE_ALGORITHM_VERSION}".encode("ascii"))
    db_uri = f"{config.DB_PATH.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)
    try:
        for table in _CACHE_SOURCE_TABLES:
            schema = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if schema is None:
                if table == "race_results":
                    raise sqlite3.OperationalError(
                        f"Feature cache source table missing: {table}"
                    )
                digest.update(f"missing:{table}".encode("utf-8"))
                continue
            digest.update(table.encode("utf-8"))
            digest.update((schema[0] or "").encode("utf-8"))
            for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid'):
                digest.update(json.dumps(
                    row, ensure_ascii=False, separators=(",", ":"), default=str,
                ).encode("utf-8"))
                digest.update(b"\n")
    finally:
        conn.close()
    return digest.hexdigest()


def _cache_path() -> Path:
    sig = _db_signature()
    return CACHE_DIR / f"features_v{NUM_FEATURES}_{sig}.npz"


def enable() -> None:
    """Turn the cache on for this process and load any existing file."""
    global _ENABLED, _CACHE, _CACHE_PATH, _DIRTY
    cache_path = _cache_path()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _CACHE = {}
    _DIRTY = False
    _CACHE_PATH = cache_path
    _ENABLED = True
    if _CACHE_PATH.exists():
        try:
            data = np.load(_CACHE_PATH, allow_pickle=False)
            keys = data["keys"]      # shape (N,) of fixed-width strings 'date|race|horse'
            features = data["features"]  # shape (N, NUM_FEATURES)
            if features.shape[1] != NUM_FEATURES:
                logger.warning(
                    f"Feature cache schema mismatch ({features.shape[1]} cols vs "
                    f"NUM_FEATURES={NUM_FEATURES}); ignoring."
                )
                return
            for k, v in zip(keys, features):
                parts = str(k).split("|", 2)
                if len(parts) == 3:
                    rd, rn, hn = parts[0], int(parts[1]), parts[2]
                    _CACHE[(rd, rn, hn)] = v
            logger.info(f"Feature cache loaded: {len(_CACHE):,} entries from {_CACHE_PATH.name}")
        except Exception as e:
            logger.warning(f"Failed to load feature cache: {e}; starting empty")
            _CACHE = {}


def disable() -> None:
    """Turn the cache off and clear state."""
    global _ENABLED, _CACHE, _CACHE_PATH, _DIRTY
    _ENABLED = False
    _CACHE = {}
    _CACHE_PATH = None
    _DIRTY = False


def is_enabled() -> bool:
    return _ENABLED


def get(race_date: str, race_number: int, horse_name: str) -> Optional[np.ndarray]:
    """Return cached feature vector or None on miss."""
    if not _ENABLED:
        return None
    return _CACHE.get((race_date, race_number, horse_name))


def put(race_date: str, race_number: int, horse_name: str, features: np.ndarray) -> None:
    """Store a feature vector. No-op when cache disabled."""
    global _DIRTY
    if not _ENABLED:
        return
    if features is None or features.shape != (NUM_FEATURES,):
        return
    key = (race_date, race_number, horse_name)
    if key in _CACHE:
        return
    _CACHE[key] = features.astype(np.float32, copy=False)
    _DIRTY = True


def save() -> None:
    """Write cache to disk if dirty. Safe no-op when nothing to write.

    Atomic write trick: numpy auto-appends `.npz` to whatever path you
    pass, so we write to `<stem>.tmp` (which numpy turns into
    `<stem>.tmp.npz`) then rename to `<stem>.npz`.
    """
    global _DIRTY
    if not _ENABLED or not _DIRTY or _CACHE_PATH is None or not _CACHE:
        return
    try:
        keys = np.array([f"{rd}|{rn}|{hn}" for (rd, rn, hn) in _CACHE.keys()])
        features = np.array(list(_CACHE.values()), dtype=np.float32)
        tmp_stem = _CACHE_PATH.parent / (_CACHE_PATH.stem + ".tmp")
        np.savez_compressed(str(tmp_stem), keys=keys, features=features)
        tmp_written = Path(str(tmp_stem) + ".npz")
        tmp_written.replace(_CACHE_PATH)
        logger.info(f"Feature cache saved: {len(_CACHE):,} entries → {_CACHE_PATH.name}")
        _DIRTY = False
    except Exception as e:
        logger.warning(f"Failed to save feature cache: {e}")
