"""Local RxNGraphormer single-step retrosynthesis HTTP service.

Serves the ReTRACE ``/single_step`` JSON contract using the vendored
RxNGraphormer runtime and the downloaded USPTO-Full checkpoint.  The
service is dependency-light at import time so request/response helpers
can be tested without PyTorch; the model stack is imported only when the
predictor is constructed or when a prediction is scored/validated.

Run with the dedicated runtime virtual environment::

    .venv-rxngraphormer/bin/python services/rxngraphormer_service.py \
        --host 127.0.0.1 --port 8010 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

LOGGER = logging.getLogger("rxngraphormer_service")

SERVICE_DIR = Path(__file__).resolve().parent
AGENT_DIR = SERVICE_DIR.parent
REPO_DIR = AGENT_DIR.parent

DEFAULT_MODEL_DIR = REPO_DIR / "assets" / "rxngraphormer" / "USPTO_full"
DEFAULT_DATASET_DIR = REPO_DIR / "assets" / "rxngraphormer" / "dataset" / "USPTO_full"
DEFAULT_CHECKPOINT = DEFAULT_MODEL_DIR / "model" / "valid_checkpoint.pt"
DEFAULT_VOCAB = DEFAULT_DATASET_DIR / "vocab_smiles.txt"

MODEL_NAME = "RxNGormer (USPTO-Full)"
MODEL_ALIASES = {
    MODEL_NAME,
    "RxNGormer",
    "RxNGormer (USPTO)",
    "rxngormer",
    "rxngraphormer",
}
DEFAULT_TOP_K = 10
DEFAULT_MAX_TOP_K = 200
DEFAULT_MAX_BEAM_SIZE = 20
DEFAULT_MAX_LENGTH = 512
DEFAULT_MAX_INPUT_LENGTH = 1024
MAX_REQUEST_BYTES = 1 << 20


class RequestError(Exception):
    """Client-facing validation error carrying an HTTP status code."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def parse_single_step_payload(
    payload: Any,
    *,
    default_topk: int = DEFAULT_TOP_K,
    max_topk: int = DEFAULT_MAX_TOP_K,
) -> dict[str, Any]:
    """Validate a ReTRACE-compatible ``/single_step`` request payload."""
    if not isinstance(payload, dict):
        raise RequestError("request body must be a JSON object")

    smiles = payload.get("smiles")
    if not isinstance(smiles, str) or not smiles.strip():
        raise RequestError("smiles must be a non-empty string")
    smiles = smiles.strip()
    if len(smiles) > 4096:
        raise RequestError("smiles is too long")

    saved = payload.get("savedOptions")
    if saved is None:
        saved = {}
    if not isinstance(saved, dict):
        raise RequestError("savedOptions must be a JSON object")

    model_list = saved.get("oneStepModel")
    if model_list is None:
        model_list = saved.get("one_step_model")
    if model_list is None:
        requested = []
    elif isinstance(model_list, str):
        requested = [model_list]
    elif isinstance(model_list, list) and all(isinstance(x, str) for x in model_list):
        requested = model_list
    else:
        raise RequestError("savedOptions.oneStepModel must be a string or list of strings")

    if requested and not any(name in MODEL_ALIASES for name in requested):
        raise RequestError(
            f"unsupported model; this service only serves {MODEL_NAME!r} "
            f"(requested={requested!r})"
        )

    topk = saved.get("topk", default_topk)
    if isinstance(topk, bool) or not isinstance(topk, int):
        raise RequestError("savedOptions.topk must be a positive integer")
    if topk < 1:
        raise RequestError("savedOptions.topk must be a positive integer")
    topk = min(topk, max(1, int(max_topk)))

    return {"smiles": smiles, "topk": topk, "model": MODEL_NAME}


def _to_python(value: Any) -> Any:
    """Recursively convert tensors / numpy values to plain Python values."""
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple)):
        return _to_python(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_to_python(item) for item in value]
    return value


def _prediction_sequences(raw_predictions: Any) -> list[list[int]]:
    """Extract the prediction token-id sequences for a single-sample batch."""
    values = _to_python(raw_predictions)
    if not values:
        return []
    # OpenNMT returns one row per batch item: [[seq1, seq2, ...]].
    if (
        len(values) == 1
        and isinstance(values[0], list)
        and values[0]
        and isinstance(values[0][0], list)
    ):
        values = values[0]
    sequences: list[list[int]] = []
    for sequence in values:
        if isinstance(sequence, list):
            sequences.append([int(token) for token in sequence])
    return sequences


def _score_values(raw_scores: Any) -> list[float]:
    values = _to_python(raw_scores)
    flattened: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, list):
            for child in item:
                visit(child)
        else:
            try:
                flattened.append(float(item))
            except (TypeError, ValueError):
                pass

    visit(values)
    return flattened


def decode_token_ids(token_ids: Iterable[int], vocab_rev: list[str]) -> str:
    """Decode one generated token-id sequence into a SMILES string."""
    ids = list(token_ids)
    if ids:
        ids = ids[:-1]  # final EOS, matching upstream eval.py
    tokens: list[str] = []
    for token_id in ids:
        index = int(token_id)
        if 0 <= index < len(vocab_rev):
            token = str(vocab_rev[index])
            if token in {"_PAD", "_SOS", "_EOS"}:
                continue
            tokens.append(token)
    return "".join("".join(tokens).split())


def canonicalize_smiles(smiles: str) -> str | None:
    """Return RDKit canonical SMILES, or None when invalid/empty."""
    text = "".join(str(smiles).split())
    if not text:
        return None
    from rdkit import Chem

    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def build_prediction_entries(
    raw_predictions: Any,
    raw_scores: Any,
    vocab_rev: list[str],
    *,
    max_items: int,
    validator=canonicalize_smiles,
) -> list[dict[str, Any]]:
    """Decode, validate and package model predictions for ReTRACE."""
    sequences = _prediction_sequences(raw_predictions)
    scores = _score_values(raw_scores)
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, sequence in enumerate(sequences):
        if len(entries) >= max_items:
            break
        smiles = decode_token_ids(sequence, vocab_rev)
        if not smiles:
            continue
        try:
            canonical = validator(smiles)
        except Exception:  # invalid chemistry should not fail the request
            canonical = None
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        score = scores[index] if index < len(scores) else 0.0
        entries.append({"reactants": canonical, "score": float(score)})
    return entries


def beam_settings(topk: int, max_beam_size: int) -> tuple[int, int]:
    """Choose beam size and n-best count for a requested top-k."""
    max_beam = max(1, int(max_beam_size))
    beam_size = min(max(1, int(topk)), max_beam)
    n_best = min(max(1, int(topk)), beam_size)
    return beam_size, n_best


class RxNGraphormerPredictor:
    """Thread-safe wrapper around the vendored RxNGraphormer model."""

    def __init__(
        self,
        *,
        model_dir: Path = DEFAULT_MODEL_DIR,
        config_path: Path | None = None,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        vocab_path: Path = DEFAULT_VOCAB,
        device: str = "cuda:0",
        max_beam_size: int = DEFAULT_MAX_BEAM_SIZE,
        max_length: int = DEFAULT_MAX_LENGTH,
    ):
        import torch
        from box import Box
        from rxngraphormer_vendor.data import load_vocab
        from rxngraphormer_vendor.model import RXNGraphormer
        from rxngraphormer_vendor.utils import update_dict_key

        model_dir = Path(model_dir).expanduser().resolve()
        config_path = Path(config_path or (model_dir / "parameters.json")).expanduser().resolve()
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        vocab_path = Path(vocab_path).expanduser().resolve()
        for label, path in (
            ("parameters.json", config_path),
            ("checkpoint", checkpoint_path),
            ("vocab", vocab_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"RxNGraphormer {label} not found: {path}")

        with config_path.open("r", encoding="utf-8") as handle:
            config_dict = json.load(handle)
        self.config = Box(config_dict)
        self.vocab = load_vocab(str(vocab_path))
        self.vocab_rev = [
            token for token, _ in sorted(self.vocab.items(), key=lambda item: item[1])
        ]

        requested_device = device or getattr(self.config, "others", {}).get("device", "cuda:0")
        if str(requested_device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {requested_device!r} requested but CUDA is unavailable")
        self.device = torch.device(requested_device)

        model = RXNGraphormer("sequence_generation", self.config, self.vocab).get_model()
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        state = update_dict_key(state)
        model.load_state_dict(state)
        model.to(self.device)
        model.eval()
        self.model = model
        self.model_dir = model_dir
        self.checkpoint_path = checkpoint_path
        self.vocab_path = vocab_path
        self.config_path = config_path
        self.max_beam_size = max(1, int(max_beam_size))
        self.max_length = max(1, int(max_length))
        self._infer_lock = threading.Lock()

    @property
    def info(self) -> dict[str, Any]:
        return {
            "model": MODEL_NAME,
            "device": str(self.device),
            "max_beam_size": self.max_beam_size,
            "max_length": self.max_length,
        }

    def predict(self, smiles: str, topk: int) -> dict[str, Any]:
        import torch
        from torch_geometric.data import Batch, Data
        from rxngraphormer_vendor.data import get_rxn_seq_info

        info = get_rxn_seq_info((smiles, "C", self.vocab, DEFAULT_MAX_INPUT_LENGTH))
        if info is None:
            raise RequestError("could not parse product SMILES")

        (
            x,
            edge_index,
            edge_attr,
            mol_index,
            _atom_mass,
            _x_oh,
            _edge_oh_attr,
            _a_graphs,
            _b_graphs,
            tgt_token_ids,
            tgt_lens,
        ) = info

        graph = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            mol_index=mol_index,
            tgt_token_ids=tgt_token_ids,
            tgt_lens=tgt_lens,
        )
        reaction_batch = Batch.from_data_list([graph]).to(self.device)
        beam_size, n_best = beam_settings(topk, self.max_beam_size)

        started = time.monotonic()
        with self._infer_lock, torch.no_grad():
            results = self.model.infer(
                reaction_batch=reaction_batch,
                batch_size=len(reaction_batch.tgt_lens),
                beam_size=beam_size,
                n_best=n_best,
                temperature=1.0,
                min_length=1,
                max_length=self.max_length,
            )
        entries = build_prediction_entries(
            results.get("predictions"),
            results.get("scores"),
            self.vocab_rev,
            max_items=topk,
        )
        LOGGER.info(
            "single_step smiles=%s topk=%d beam=%d returned=%d elapsed=%.2fs",
            smiles, topk, beam_size, len(entries), time.monotonic() - started,
        )
        return entries


class ServiceState:
    def __init__(
        self,
        predictor: RxNGraphormerPredictor,
        *,
        default_topk: int = DEFAULT_TOP_K,
        max_topk: int = DEFAULT_MAX_TOP_K,
    ):
        self.predictor = predictor
        self.default_topk = int(default_topk)
        self.max_topk = int(max_topk)

    def handle_single_step(self, payload: Any) -> dict[str, Any]:
        request = parse_single_step_payload(
            payload,
            default_topk=self.default_topk,
            max_topk=self.max_topk,
        )
        entries = self.predictor.predict(request["smiles"], request["topk"])
        if not entries:
            return {
                "status": "error",
                "message": "model produced no valid reactant SMILES",
                "one_step_results": {"reactants": [], "scores": []},
            }
        return {
            "status": "success",
            "one_step_results": {
                "reactants": [entry["reactants"] for entry in entries],
                "scores": [entry["score"] for entry in entries],
                "model_full_name": [MODEL_NAME] * len(entries),
                "weight": [1.0] * len(entries),
                "costs": [0.0] * len(entries),
            },
        }


class _Handler(BaseHTTPRequestHandler):
    server_version = "RxNGraphormerService/1.0"

    @property
    def state(self) -> ServiceState:
        return self.server.state  # type: ignore[attr-defined]

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in {"/health", "/healthz", "/"}:
            self._send_json(
                200,
                {"status": "ok", "ready": True, **self.state.predictor.info},
            )
            return
        self._send_json(404, {"status": "error", "message": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in {
            "/single_step",
            "/api/single_step",
            "/retroplanner/api/single_step",
        }:
            self._send_json(404, {"status": "error", "message": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length < 0 or length > MAX_REQUEST_BYTES:
                raise RequestError("request body is too large", 413)
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise RequestError(f"invalid JSON body: {error}", 400) from error
            result = self.state.handle_single_step(payload)
            self._send_json(200, result)
        except RequestError as error:
            self._send_json(error.status_code, {"status": "error", "message": str(error)})
        except Exception as error:  # pragma: no cover - defensive boundary
            LOGGER.exception("single_step failed")
            self._send_json(
                500,
                {"status": "error", "message": f"inference failed: {type(error).__name__}: {error}"},
            )

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local RxNGraphormer single-step service")
    parser.add_argument("--host", default=os.environ.get("RXNG_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("RXNG_PORT", "8010")))
    parser.add_argument("--model-dir", default=os.environ.get("RXNG_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    parser.add_argument("--config", default=os.environ.get("RXNG_CONFIG"))
    parser.add_argument("--checkpoint", default=os.environ.get("RXNG_CHECKPOINT", str(DEFAULT_CHECKPOINT)))
    parser.add_argument("--vocab", default=os.environ.get("RXNG_VOCAB", str(DEFAULT_VOCAB)))
    parser.add_argument("--device", default=os.environ.get("RXNG_DEVICE", "cuda:0"))
    parser.add_argument(
        "--max-beam-size", type=int,
        default=int(os.environ.get("RXNG_MAX_BEAM_SIZE", str(DEFAULT_MAX_BEAM_SIZE))),
    )
    parser.add_argument(
        "--max-length", type=int,
        default=int(os.environ.get("RXNG_MAX_LENGTH", str(DEFAULT_MAX_LENGTH))),
    )
    parser.add_argument(
        "--max-topk", type=int,
        default=int(os.environ.get("RXNG_MAX_TOP_K", str(DEFAULT_MAX_TOP_K))),
    )
    parser.add_argument(
        "--default-topk", type=int,
        default=int(os.environ.get("RXNG_DEFAULT_TOP_K", str(DEFAULT_TOP_K))),
    )
    parser.add_argument("--log-level", default=os.environ.get("RXNG_LOG_LEVEL", "INFO"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if str(AGENT_DIR) not in sys.path:
        sys.path.insert(0, str(AGENT_DIR))

    LOGGER.info("loading RxNGraphormer model from %s on %s", args.model_dir, args.device)
    predictor = RxNGraphormerPredictor(
        model_dir=Path(args.model_dir),
        config_path=Path(args.config) if args.config else None,
        checkpoint_path=Path(args.checkpoint),
        vocab_path=Path(args.vocab),
        device=args.device,
        max_beam_size=args.max_beam_size,
        max_length=args.max_length,
    )
    state = ServiceState(predictor, default_topk=args.default_topk, max_topk=args.max_topk)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    LOGGER.info("RxNGraphormer service ready at http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
