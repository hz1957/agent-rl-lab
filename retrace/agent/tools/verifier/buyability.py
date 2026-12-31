"""Buyability lookup chain.

Order of resolution for each leaf SMILES:
  1. Enamine Building Blocks Stock pickle (~574k canonical SMILES)
  2. molbloom ZINC20 bloom filter (fast probabilistic, may have false positives)
  3. Multi-vendor sqlite DB (source_mols.db) — building_blocks then metabolites tables
  4. Legacy CSV stocks (vendor/legacy_retro_planner/building_block_dataset/*.csv)

Returns the first hit with a tagged ``source``; if all fail, ``source = "none"``.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import pickle
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)


def _canonicalize(s: str) -> str:
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        if m is None:
            return s
        return Chem.MolToSmiles(m)
    except Exception:
        return s


# ── molbloom filter loading guard ────────────────────────────────────────
# molbloom.buy() implicitly downloads a ~2GB bloom filter from Dropbox when
# the cached file is absent, with no timeout, and its module-global filter
# cache is not thread-safe. Guard both: only use an already-cached filter,
# and serialize buy() so parallel workers never load it concurrently.
_molbloom_lock = threading.Lock()


def _molbloom_filter_path(
    cache_dir: Optional[str] = None, catalog: str = "zinc20"
) -> Path:
    if cache_dir is None:
        try:
            import molbloom
            cache_dir = getattr(molbloom, "_DEFAULT_PATH", None)
        except Exception:
            cache_dir = None
        if not cache_dir:
            cache_dir = os.path.join(
                os.path.expanduser("~"), ".cache", "molbloom"
            )
    return Path(cache_dir) / f"{catalog}.bloom"


# ── Enamine pickle index singleton ───────────────────────────────────────
_enamine_index: Optional[Dict[str, Dict[str, Any]]] = None
_enamine_lock = threading.Lock()


def _load_enamine_index(pkl_path: str) -> Dict[str, Dict[str, Any]]:
    global _enamine_index
    if _enamine_index is not None:
        return _enamine_index
    with _enamine_lock:
        if _enamine_index is not None:
            return _enamine_index
        path = Path(pkl_path)
        if not path.exists():
            logger.warning("Enamine index pickle not found: %s", path)
            _enamine_index = {}
            return _enamine_index
        try:
            with open(path, "rb") as fh:
                _enamine_index = pickle.load(fh)
            logger.info("Loaded Enamine index: %d entries", len(_enamine_index))
        except Exception as exc:
            logger.warning("Enamine index load failed: %s", exc)
            _enamine_index = {}
        return _enamine_index


# ── Buyability sqlite singleton ──────────────────────────────────────────
_buyability_indexed_paths: Set[str] = set()
_buyability_lock = threading.Lock()


def _ensure_buyability_indexes(db_path: str, conn: sqlite3.Connection) -> None:
    if db_path in _buyability_indexed_paths:
        return
    with _buyability_lock:
        if db_path in _buyability_indexed_paths:
            return
        try:
            conn.execute("CREATE INDEX IF NOT EXISTS idx_bb_smiles ON building_blocks(smiles)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_met_smiles ON metabolites(smiles)")
            conn.commit()
        except Exception as exc:
            logger.debug("buyability index creation skipped: %s", exc)
        _buyability_indexed_paths.add(db_path)


# ── Legacy CSV stocks (sqlite-backed canonical index, cached on disk) ─────
# The legacy CSV path used to stream and RDKit-canonicalize every row inside
# lookup() under a global lock. Zinc's 10.3M-row stock took ~43 minutes, which
# held the lock and stalled all explore_branches workers past the tool timeout.
# Now we reuse the canonical sqlite stock index shared with check_buyability
# (``.cache/stock_canonical/<name>_<path-key>.sqlite``); an existing sqlite is
# opened read-only in milliseconds, and a missing one is built once on disk.
_legacy_cache: Dict[Tuple[str, ...], List[Any]] = {}
_legacy_lock = threading.Lock()


def _legacy_csv_paths(source: str | Iterable[str]) -> List[Path]:
    """Expand a directory path or an iterable of file/dir paths into CSVs."""
    if isinstance(source, (str, os.PathLike)):
        sources = [source]
    else:
        sources = list(source)
    paths: List[Path] = []
    for raw in sources:
        p = Path(raw).expanduser()
        if p.is_dir():
            paths.extend(sorted(p.glob("*.csv")))
        elif p.is_file() and p.suffix.lower() == ".csv":
            paths.append(p)
    return paths


def _stock_cache_key(path: str) -> str:
    """Same cache key scheme as CheckBuyabilityTool._load_stock_cached."""
    try:
        st = os.stat(path)
        raw = f"{path}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        raw = path
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _resolve_stock_sqlite(csv_path: str) -> str:
    """Return path to (and build if absent) canonical sqlite index for CSV."""
    from tools.check_buyability import (
        _CACHE_DIR,
        CheckBuyabilityTool,
        _build_sqlite_from_iter,
    )

    os.makedirs(_CACHE_DIR, exist_ok=True)
    # The sqlite cache key embeds the exact path string used by whoever built
    # it (check_buyability gets the configured stock path, which may contain
    # symlinks or ".."). Try the raw path, abspath and realpath variants.
    variants = []
    for v in (csv_path, os.path.abspath(csv_path), os.path.realpath(csv_path)):
        if v not in variants:
            variants.append(v)
    suffixes = [f"_{_stock_cache_key(v)}.sqlite" for v in variants]
    try:
        names = sorted(os.listdir(_CACHE_DIR))
    except OSError:
        names = []
    for suffix in suffixes:
        for name in names:
            if name.endswith(suffix):
                return os.path.join(_CACHE_DIR, name)
    key = _stock_cache_key(csv_path)
    sqlite_path = os.path.join(
        _CACHE_DIR, f"{Path(csv_path).stem}_{key}.sqlite"
    )
    logger.info("Building canonical stock sqlite for %s -> %s", csv_path, sqlite_path)
    mols = CheckBuyabilityTool._load_stock(csv_path)
    n = _build_sqlite_from_iter(sqlite_path, mols)
    logger.info("Wrote canonical stock sqlite: %s (%d mols)", sqlite_path, n)
    return sqlite_path


def _load_legacy_csvs(source: str | Iterable[str]) -> List[Any]:
    """Return sqlite-backed canonical stock indexes for legacy CSVs.

    ``source`` may be a directory (all ``*.csv`` inside) or an iterable of
    CSV files/directories. Missing paths are ignored. Returned objects support
    ``canon in index`` and are shared across BuyabilityChain instances.
    """
    if isinstance(source, (str, os.PathLike)):
        key_parts = [str(Path(source).expanduser())]
    else:
        key_parts = [str(Path(p).expanduser()) for p in source]
    key = tuple(sorted(set(key_parts)))
    if not key:
        return []
    with _legacy_lock:
        cached = _legacy_cache.get(key)
        if cached is not None:
            return cached
        from tools.check_buyability import _StockIndex

        indexes: List[Any] = []
        for csv_path in _legacy_csv_paths(key):
            try:
                sqlite_path = _resolve_stock_sqlite(str(csv_path))
                con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
                try:
                    n = con.execute("SELECT COUNT(*) FROM smi").fetchone()[0]
                finally:
                    con.close()
                indexes.append(_StockIndex(sqlite_path, count=int(n)))
                logger.info(
                    "Loaded legacy stock index %s (%d mols)", csv_path, int(n)
                )
            except Exception as exc:
                logger.warning("Skipping CSV %s: %s", csv_path, exc)
                continue
        _legacy_cache[key] = indexes
        return indexes


# ── Public interface ─────────────────────────────────────────────────────


class BuyabilityChain:
    """Stateful chain — caches DB connection and indexes per-process."""

    def __init__(
        self,
        enamine_pkl: Optional[str] = None,
        buyability_db: Optional[str] = None,
        legacy_csv_dir: Optional[str] = None,
        legacy_csv_files: Optional[Sequence[str]] = None,
        use_molbloom: bool = True,
        molbloom_cache_dir: Optional[str] = None,
    ):
        self.enamine_pkl = enamine_pkl
        self.buyability_db = buyability_db
        self.legacy_csv_dir = legacy_csv_dir
        self.legacy_csv_files = list(legacy_csv_files) if legacy_csv_files else None
        self.use_molbloom = use_molbloom
        self.molbloom_cache_dir = molbloom_cache_dir

    def lookup(self, smiles: str) -> Dict[str, Any]:
        """Return ``{smiles, source, catalog_id}`` (canonical input)."""
        canon = _canonicalize(smiles)

        # 1. Enamine pickle
        if self.enamine_pkl:
            idx = _load_enamine_index(self.enamine_pkl)
            entry = idx.get(canon)
            if entry:
                return {
                    "smiles": canon,
                    "source": "enamine",
                    "catalog_id": entry.get("catalog_id", ""),
                }

        # 2. molbloom (ZINC20) — best-effort
        if self.use_molbloom:
            try:
                import molbloom
                filter_path = _molbloom_filter_path(self.molbloom_cache_dir)
                if not filter_path.is_file():
                    raise FileNotFoundError(
                        f"molbloom zinc20 filter missing at {filter_path} "
                        "(on-demand download disabled; pre-populate the cache)"
                    )
                with _molbloom_lock:
                    hit = molbloom.buy(canon, catalog="zinc20")
                if hit:
                    return {"smiles": canon, "source": "molbloom", "catalog_id": None}
            except Exception as exc:
                # Don't fail the lookup, but DO surface that the molbloom path
                # is degraded — otherwise a broken install (version skew,
                # missing catalog) silently turns every molbloom check into a
                # miss and buyability quietly under-reports. Warn once.
                if not getattr(self, "_molbloom_warn_emitted", False):
                    logger.warning(
                        "molbloom buyability check failed (%s: %s); "
                        "disabling molbloom for this session and falling back "
                        "to sqlite/stock lookups.",
                        type(exc).__name__, exc,
                    )
                    self._molbloom_warn_emitted = True
                    self.use_molbloom = False

        # 3. Multi-vendor sqlite DB
        if self.buyability_db and os.path.exists(self.buyability_db):
            try:
                conn = sqlite3.connect(self.buyability_db)
                conn.row_factory = sqlite3.Row
                _ensure_buyability_indexes(self.buyability_db, conn)
                row = conn.execute(
                    "SELECT * FROM building_blocks WHERE smiles = ? LIMIT 1",
                    (canon,),
                ).fetchone()
                if row is not None:
                    cid = None
                    for col in ("mcule_id", "sigma_id", "zinc_id", "molport_id"):
                        try:
                            v = row[col]
                            if v:
                                cid = f"{col}={v}"
                                break
                        except Exception:
                            continue
                    conn.close()
                    return {"smiles": canon, "source": "buyability_db", "catalog_id": cid}
                row = conn.execute(
                    "SELECT * FROM metabolites WHERE smiles = ? LIMIT 1",
                    (canon,),
                ).fetchone()
                conn.close()
                if row is not None:
                    return {"smiles": canon, "source": "metabolite_db", "catalog_id": None}
            except Exception as exc:
                logger.debug("buyability DB lookup failed for %s: %s", canon, exc)

        # 4. Legacy CSV stocks
        if self.legacy_csv_dir or self.legacy_csv_files:
            sources: List[str] = []
            if self.legacy_csv_dir:
                sources.append(self.legacy_csv_dir)
            if self.legacy_csv_files:
                sources.extend(self.legacy_csv_files)
            stock_indexes = _load_legacy_csvs(sources)
            if any(canon in idx for idx in stock_indexes):
                return {"smiles": canon, "source": "legacy_csv", "catalog_id": None}

        return {"smiles": canon, "source": "none", "catalog_id": None}

    def evaluate_leaves(self, leaf_smiles: Iterable[str]) -> Dict[str, Any]:
        """Look up every leaf, return aggregate buyability and per-leaf detail."""
        leaves: List[Dict[str, Any]] = []
        n_buy = 0
        for s in leaf_smiles:
            res = self.lookup(s)
            leaves.append(res)
            if res["source"] != "none":
                n_buy += 1
        frac = (n_buy / len(leaves)) if leaves else 0.0
        return {"fraction": frac, "leaves": leaves, "n_total": len(leaves), "n_buyable": n_buy}
