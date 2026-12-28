"""Optional online deployment checks for ``main.py check-config --online``.

Probes the configured HTTP services and verifies that required local assets and
credentials exist.  Never prints or returns credential values.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from core.deployment import (
    ENGINE_ENDPOINTS,
    engine_url,
    retroplanner_urls,
    shared_engines,
    stock_path,
)
from core.llm_client import _load_dotenv_once, primary_api_key


@dataclass
class CheckResult:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str


def _health_url(url: str) -> str:
    """Derive a health-check URL from a service endpoint."""
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if path.endswith("/single_step"):
        path = path[: -len("/single_step")]
    if not path.endswith("/health"):
        path = path + "/health"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _probe_health(url: str, timeout: float) -> Tuple[Optional[int], str, Optional[str]]:
    """Return ``(status_code, body_text, error)`` for a health endpoint."""
    try:
        resp = requests.get(url, timeout=timeout, allow_redirects=True)
        return resp.status_code, resp.text[:4096], None
    except Exception as exc:  # noqa: BLE001 - report failure type only
        return None, "", type(exc).__name__


def _probe_result(name: str, url: str, timeout: float) -> CheckResult:
    status, body, error = _probe_health(_health_url(url), timeout)
    if status is None:
        return CheckResult(name, "fail", f"unreachable ({error})")
    if 200 <= status < 300:
        ready = None
        try:
            parsed = json.loads(body) if body else None
            if isinstance(parsed, dict) and "ready" in parsed:
                ready = parsed["ready"]
        except (ValueError, TypeError):
            ready = None
        if ready is False:
            return CheckResult(name, "fail", "HTTP 200 but service reports ready=false")
        return CheckResult(name, "ok", f"HTTP {status}")
    if status in (404, 405):
        return CheckResult(name, "warn", f"reachable, health endpoint returned HTTP {status}")
    return CheckResult(name, "fail", f"HTTP {status}")


def _check_assets(config: dict, base_dir: Path) -> List[CheckResult]:
    results: List[CheckResult] = []

    stocks = config.get("stocks") or {}
    if not isinstance(stocks, dict) or not stocks:
        results.append(CheckResult("stocks", "warn", "no stock files configured"))
    else:
        for stock_name, rel_path in stocks.items():
            path = stock_path(base_dir, rel_path)
            if path.is_file():
                results.append(CheckResult(f"stock:{stock_name}", "ok", str(path)))
            else:
                results.append(CheckResult(f"stock:{stock_name}", "fail", f"missing: {path}"))

    templates = config.get("templates") or {}
    dataset_dir = os.getenv("RETRO_TEMPLATE_DATASET_DIR") or templates.get("dataset_dir")
    if dataset_dir:
        tpath = Path(dataset_dir).expanduser()
        if not tpath.is_absolute():
            tpath = base_dir / tpath
        if tpath.exists():
            results.append(CheckResult("templates.dataset_dir", "ok", str(tpath)))
        else:
            results.append(CheckResult("templates.dataset_dir", "fail", f"missing: {tpath}"))
    else:
        results.append(CheckResult("templates.dataset_dir", "warn", "not configured"))

    precedent = config.get("precedent_recall") or {}
    if precedent.get("enabled", True):
        db_root = precedent.get("db_root")
        if db_root:
            ppath = Path(db_root).expanduser()
            if not ppath.is_absolute():
                ppath = base_dir / ppath
            if ppath.exists():
                results.append(CheckResult("precedent_recall.db_root", "ok", str(ppath)))
            else:
                results.append(CheckResult("precedent_recall.db_root", "fail", f"missing: {ppath}"))

    verifier = config.get("verifier") or {}
    if verifier.get("enabled", True):
        cost = verifier.get("cost") or {}
        for field in ("enamine_index", "buyability_db"):
            value = cost.get(field)
            if not value:
                continue
            apath = Path(value).expanduser()
            if not apath.is_absolute():
                apath = base_dir / apath
            if apath.exists():
                results.append(CheckResult(f"verifier.cost.{field}", "ok", str(apath)))
            else:
                results.append(CheckResult(f"verifier.cost.{field}", "fail", f"missing: {apath}"))
        legacy = cost.get("legacy_csvs")
        if legacy:
            entries = [legacy] if isinstance(legacy, str) else list(legacy)
            for entry in entries:
                lpath = Path(entry).expanduser()
                if not lpath.is_absolute():
                    lpath = base_dir / lpath
                if lpath.exists():
                    results.append(CheckResult("verifier.cost.legacy_csvs", "ok", str(lpath)))
                else:
                    results.append(CheckResult("verifier.cost.legacy_csvs", "fail", f"missing: {lpath}"))
    return results


def _check_credentials(config: dict) -> List[CheckResult]:
    results: List[CheckResult] = []
    llm = config.get("llm") or {}
    base_url = config.get("llm_base_url") or llm.get("base_url") or ""
    if primary_api_key(base_url):
        results.append(CheckResult("llm.credential", "ok", "configured"))
    else:
        results.append(CheckResult(
            "llm.credential", "fail",
            "missing credential (set LLM_API_KEY or host-specific variable)",
        ))

    clients = [("llm", llm)]
    post = config.get("postprocess") or {}
    if post.get("enabled"):
        clients.append(("postprocess", post))
    for name, client in clients:
        fallback = client.get("fallback") or {}
        if not fallback.get("enabled"):
            continue
        fb_url = fallback.get("base_url") or "https://openrouter.ai/api/v1"
        host = urlsplit(fb_url).hostname or ""
        if host == "openrouter.ai":
            var = "OPENROUTER_API_KEY"
        elif host == "api.openai.com":
            var = "OPENAI_API_KEY"
        else:
            var = "LLM_FALLBACK_API_KEY"
        if os.getenv(var) or (host == "openrouter.ai" and os.getenv("LLM_API_KEY")):
            results.append(CheckResult(f"{name}.fallback.credential", "ok", "configured"))
        else:
            results.append(CheckResult(
                f"{name}.fallback.credential", "fail", f"missing credential (set {var})",
            ))
    return results


def _check_services(config: dict, timeout: float) -> List[CheckResult]:
    results: List[CheckResult] = []

    neural = config.get("neural_retro") or {}
    if neural.get("enabled", False):
        engines = set(neural.get("engines", ["graph_retrosyn", "rxngraphormer", *ENGINE_ENDPOINTS]))
        if shared_engines(neural):
            urls = retroplanner_urls(neural)
            if not urls:
                results.append(CheckResult("retroplanner", "fail", "no URL configured"))
            else:
                url_list = urls if isinstance(urls, list) else [urls]
                for index, url in enumerate(url_list):
                    label = "retroplanner" if len(url_list) == 1 else f"retroplanner[{index}]"
                    results.append(_probe_result(label, url, timeout))
        for engine in sorted(engines & set(ENGINE_ENDPOINTS)):
            url = engine_url(neural, engine)
            if url:
                results.append(_probe_result(engine, url, timeout))
        if "template_relevance" in engines:
            url = neural.get("template_relevance_url")
            if url:
                results.append(_probe_result("template_relevance", url, timeout))

    verifier = config.get("verifier") or {}
    if verifier.get("enabled", True):
        feasibility = verifier.get("feasibility") or {}
        rater = feasibility.get("rater") or {}
        rater_url = os.getenv("REACTION_RATER_URL") or rater.get("http_url")
        if rater_url:
            rater_urls = rater_url if isinstance(rater_url, list) else [rater_url]
            for index, url in enumerate(rater_urls):
                label = "rater" if len(rater_urls) == 1 else f"rater[{index}]"
                results.append(_probe_result(label, url, timeout))
        greenness = verifier.get("greenness") or {}
        condition_url = os.getenv("CONDITION_PREDICTOR_URL") or greenness.get("condition_http_url")
        if condition_url:
            results.append(_probe_result("condition", condition_url, timeout))
    return results


def run_online_checks(config: dict, timeout: float = 5.0) -> List[CheckResult]:
    """Run credential, local asset, and HTTP health checks."""
    _load_dotenv_once()
    base_dir = Path(config.get("base_dir") or Path(__file__).resolve().parents[1])
    results: List[CheckResult] = []
    results.extend(_check_credentials(config))
    results.extend(_check_assets(config, base_dir))
    results.extend(_check_services(config, timeout))
    return results
