"""Regression tests for the molbloom path in BuyabilityChain.

molbloom's ``buy()`` downloads a multi-GB bloom filter from Dropbox on first
use when the cache file is absent, with no timeout. Inside ``explore_branches``
this happens concurrently from every branch worker, which blew past the
300s tool timeout in real runs. The chain must:
  * never trigger an implicit network download from ``lookup()``;
  * serialize molbloom filter loading across concurrent workers.
"""

import threading
import time

from tools.verifier.buyability import BuyabilityChain


def test_missing_catalog_does_not_trigger_download(tmp_path, monkeypatch):
    import urllib.request

    import molbloom

    buy_calls = []

    def _fake_buy(*args, **kwargs):
        buy_calls.append(args)
        return True

    def _forbidden_download(*args, **kwargs):
        raise AssertionError("lookup() must not download the molbloom catalog")

    monkeypatch.setattr(molbloom, "buy", _fake_buy)
    monkeypatch.setattr(urllib.request, "urlretrieve", _forbidden_download)

    chain = BuyabilityChain(
        use_molbloom=True, molbloom_cache_dir=str(tmp_path)
    )
    assert chain.lookup("CCO")["source"] == "none"
    assert chain.lookup("CC(=O)O")["source"] == "none"
    assert buy_calls == []
    # Missing catalog disables molbloom for this chain (warned once).
    assert chain.use_molbloom is False


def test_existing_catalog_load_is_serialized_across_threads(tmp_path, monkeypatch):
    import molbloom

    (tmp_path / "zinc20.bloom").write_bytes(b"fake-bloom")

    state = {"active": 0, "peak": 0, "calls": 0}
    state_lock = threading.Lock()

    def _fake_buy(smiles, catalog="zinc20", **kwargs):
        with state_lock:
            state["active"] += 1
            state["calls"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.03)
        with state_lock:
            state["active"] -= 1
        return smiles == "CCO"

    monkeypatch.setattr(molbloom, "buy", _fake_buy)

    chain = BuyabilityChain(
        use_molbloom=True, molbloom_cache_dir=str(tmp_path)
    )
    results = []
    results_lock = threading.Lock()

    def _worker():
        res = chain.lookup("CCO")
        with results_lock:
            results.append(res)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive()

    assert state["peak"] == 1
    assert state["calls"] == 6
    assert len(results) == 6
    assert all(r["source"] == "molbloom" for r in results)


def test_legacy_stock_lookup_reuses_cached_sqlite(tmp_path, monkeypatch):
    """Legacy CSV lookup must use the on-disk sqlite index, never re-parse."""
    import time

    import tools.check_buyability as cb
    from tools.verifier import buyability as bv

    monkeypatch.setattr(cb, "_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(bv, "_legacy_cache", {})

    stock = tmp_path / "stock.csv"
    stock.write_text("smiles\nCCO\nCCC\n")

    chain = BuyabilityChain(legacy_csv_files=[str(stock)], use_molbloom=False)
    assert chain.lookup("CCO")["source"] == "legacy_csv"

    # Drop in-memory cache and forbid CSV parsing; lookup must still hit
    # via the cached sqlite index and stay fast.
    monkeypatch.setattr(bv, "_legacy_cache", {})

    def _forbidden_reparse(cls, path):
        raise AssertionError("lookup() must reuse cached sqlite, not re-parse CSV")

    monkeypatch.setattr(cb.CheckBuyabilityTool, "_load_stock", classmethod(_forbidden_reparse))

    fresh = BuyabilityChain(legacy_csv_files=[str(stock)], use_molbloom=False)
    t0 = time.monotonic()
    assert fresh.lookup("CCC")["source"] == "legacy_csv"
    assert fresh.lookup("CCN")["source"] == "none"
    assert time.monotonic() - t0 < 2.0
