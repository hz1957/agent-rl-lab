"""Read RetroNova benchmark steps and score the RetroEnv agent's ranked candidates."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from retroenv.environment import RetroRouteSession
from retroenv.models import RetroTask
from retroenv.reactions import ReactionLibrary
from retroenv.tools import tool_spec
from retroenv_openenv.client import ToolOutcome

from . import benchmark_chem as chem
from .benchmark_chem import Species

Mode = Literal["all", "substrate", "reference"]
LEGACY_MODES: tuple[Mode, ...] = ("all", "substrate")
MODES: tuple[Mode, ...] = (*LEGACY_MODES, "reference")
REFERENCE_AUXILIARIES = "reference_auxiliaries.json"
DEFAULT_TOP_K = (1, 3, 5, 10)
BENCHMARK_TOOLS = (
    "inspect_molecule",
    "pubchem_lookup",
    "reaction_precedent_search",
    "validate_disconnection",
    "reaction_class_lookup",
    "emit_routes",
)


@dataclass(frozen=True)
class GoldAnswer:
    label: str
    all_reactants: Species
    substrates: Species
    leaf_reactants: Species = frozenset()
    leaf_substrates: Species = frozenset()
    allowed_auxiliaries: Species = frozenset()

    def matches(self, candidate: Species, mode: Mode) -> bool:
        if mode == "reference":
            return (
                chem.covers(self.substrates or self.all_reactants, candidate)
                and chem.covers(candidate, self.all_reactants | self.allowed_auxiliaries)
            ) or (
                chem.covers(self.leaf_substrates or self.leaf_reactants, candidate)
                and chem.covers(candidate, self.leaf_reactants)
            )
        if mode == "substrate" and (self.substrates or self.leaf_substrates):
            return chem.covers(self.substrates, candidate) or chem.covers(self.leaf_substrates, candidate)
        return chem.set_equivalent(self.all_reactants, candidate) or chem.set_equivalent(self.leaf_reactants, candidate)


@dataclass(frozen=True)
class Question:
    tier: str
    entry_id: str
    step_index: int | str
    target: str
    answers: tuple[GoldAnswer, ...]
    substrate_source: str

    @property
    def key(self) -> str:
        return f"{self.tier}/{self.entry_id}/{self.step_index}"


def reference_auxiliary_files(paths: list[Path]) -> list[Path]:
    sidecars = dict.fromkeys(path.resolve().with_name(REFERENCE_AUXILIARIES) for path in paths)
    return [path for path in sidecars if path.is_file()]


def _load_reference_auxiliaries(path: Path) -> dict[str, Species]:
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, dict):
        raise ValueError(f"{path}: expected auxiliary groups keyed by question ID")
    result = {}
    for question, entry in records.items():
        values = entry.get("allowed_auxiliaries") if isinstance(entry, dict) else None
        if not isinstance(values, list) or any(
            not isinstance(value, str) or chem.canonical(value) is None for value in values
        ):
            raise ValueError(f"{path}: {question} must declare allowed_auxiliaries as a list of valid SMILES")
        result[question] = chem.components(values)
    return result


def _substrates(details: list[dict]) -> tuple[Species, str]:
    labels, inferred = [], []
    for detail in details:
        if not isinstance(detail, dict) or not detail.get("smiles"):
            continue
        role = str(detail.get("role") or "").lower()
        smiles = detail["smiles"]
        if role == "substrate":
            labels.append(smiles)
        elif role == "substrate_or_reagent":
            library = chem.reagent_library()
            if smiles not in library and chem.canonical(smiles) not in library:
                inferred.append(smiles)
    values = chem.components(labels + inferred)
    source = "inferred" if inferred else "labelled" if values else "full_fallback"
    return values, source


def _recorded_auxiliaries(row: dict, details: list[dict]) -> Species:
    auxiliaries = [
        detail for detail in details if isinstance(detail, dict)
        and str(detail.get("role") or "").lower() in chem.REAGENT_ROLES
    ]
    conditions = row.get("conditions")
    solvents = conditions.get("solvents") if isinstance(conditions, dict) else None
    if isinstance(solvents, list):
        auxiliaries.extend(solvent for solvent in solvents if isinstance(solvent, dict))
    return chem.components([
        value for entry in auxiliaries
        if isinstance(value := entry.get("smiles"), str) and chem.canonical(value) is not None
    ])


def _alternative(option: dict) -> GoldAnswer:
    final = option.get("final_step") or {}
    preceding = option.get("preceding_steps") or []
    intermediates = [step["product"] for step in preceding if step.get("product")]
    leaf_substrates, leaf_reagents = [], []
    for step in [*preceding, final]:
        for key, leaves in (("reactants", leaf_substrates), ("reagents", leaf_reagents)):
            for value in step.get(key) or []:
                if not any(chem.same_molecule(value, product) for product in intermediates):
                    leaves.append(value)
    substrates = final.get("reactants") or []
    reagents = final.get("reagents") or []
    return GoldAnswer(
        str(option.get("id") or "alt"),
        chem.components(substrates + reagents),
        chem.components(substrates),
        chem.components(leaf_substrates + leaf_reagents),
        chem.components(leaf_substrates),
    )


def load_questions(paths: list[Path], steps: str = "all") -> tuple[list[Question], list[dict[str, str]]]:
    questions: dict[str, Question] = {}
    notes: list[dict[str, str]] = []
    auxiliary_groups = {path.parent: _load_reference_auxiliaries(path) for path in reference_auxiliary_files(paths)}
    for path in paths:
        allowed_auxiliaries = auxiliary_groups.get(path.resolve().parent, {})
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = document.get("reactions") if isinstance(document, dict) else document
        alternatives = document.get("alternatives") if isinstance(document, dict) else {}
        alternatives = alternatives if isinstance(alternatives, dict) else {}
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError(f"{path}: expected a list of reaction records.")

        entries = [(str(row.get("entry_id") or f"entry-{index}"), row) for index, row in enumerate(rows)]
        if steps == "final":
            by_entry: dict[str, list[dict]] = defaultdict(list)
            for entry_id, row in entries:
                if row.get("is_final_step") is True:
                    by_entry[entry_id].append(row)
            for entry_id in dict.fromkeys(entry_id for entry_id, _ in entries):
                finals = by_entry[entry_id]
                if len(finals) != 1 or (
                    finals[0].get("entry_inchikey") and finals[0].get("product_inchikey") != finals[0]["entry_inchikey"]
                ):
                    notes.append({"question": f"{path.stem}/{entry_id}", "reason": "no unique final step matching entry identity"})
                    finals.clear()
            entries = [(entry_id, row) for entry_id, row in entries if any(row is final for final in by_entry[entry_id])]

        targets: dict[str, list[str]] = defaultdict(list)
        for entry_id, row in entries:
            step_index = row.get("step_index") or 0
            label = f"{path.stem}/{entry_id}/{step_index}"
            left, separator, right = (row.get("reaction_smiles") or "").partition(">>")
            target = row.get("product_canonical") or (right.strip() if separator else "")
            raw_reactants = row.get("reactants_canonical") or ([left] if separator else [])
            lhs = chem.components(raw_reactants)
            if not target or not lhs:
                raise ValueError(f"{label}: missing target or ground-truth reactants")
            details = row.get("reactant_details") or []
            substrates, substrate_source = _substrates(details)
            auxiliaries = _recorded_auxiliaries(row, details) | allowed_auxiliaries.get(label, frozenset())
            answers = [GoldAnswer("primary", lhs, substrates, allowed_auxiliaries=auxiliaries)]
            options = alternatives.get(entry_id)
            if isinstance(options, list):
                for option in options:
                    if not isinstance(option, dict):
                        continue
                    product = (option.get("final_step") or {}).get("product")
                    if product and chem.same_molecule(product, target):
                        answers.append(_alternative(option))
            question = Question(path.stem, entry_id, step_index, target, tuple(answers), substrate_source)
            if question.key in questions:
                raise ValueError(f"Duplicate question {question.key}")
            questions[question.key] = question
            targets[entry_id].append(target)

        for entry_id, options in alternatives.items():
            if entry_id not in targets or not isinstance(options, list):
                continue
            for option in options:
                if not isinstance(option, dict):
                    continue
                product = (option.get("final_step") or {}).get("product")
                if not product or not any(chem.same_molecule(product, target) for target in targets[entry_id]):
                    notes.append({
                        "question": f"{path.stem}/{entry_id}",
                        "reason": f"alternative {option.get('id') or 'alt'} matches no selected target",
                    })
    return list(questions.values()), notes


def _leaves(node: dict) -> list[str]:
    if node["type"] != "mol":
        raise ValueError("expected a molecule node")
    children = node.get("children", [])
    if not children:
        smiles = node["smiles"]
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("expected a nonempty precursor SMILES")
        return [smiles]
    (reaction,) = children
    if reaction["type"] != "reaction" or not reaction["children"]:
        raise ValueError("expected a reaction with precursor children")
    return [value for precursor in reaction["children"] for value in _leaves(precursor)]


def ranked_precursors(submission: Any, target: str) -> list[Species]:
    """Normalize each submitted route's leaf precursors without changing rank."""
    if isinstance(submission, str):
        try:
            submission = json.loads(submission)
        except ValueError:
            return []
    routes = submission.get("routes") if isinstance(submission, dict) else None
    if not isinstance(routes, list):
        return []
    precursors = []
    for route in routes:
        try:
            if not route["children"] or not chem.same_molecule(route["smiles"], target):
                raise ValueError("invalid target root")
            precursors.append(chem.components(_leaves(route)))
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            precursors.append(frozenset())
    return precursors


def score_question(question: Question, mode: Mode, episode: dict | None) -> dict[str, Any]:
    candidates = ranked_precursors(episode.get("submission"), question.target) if episode else []
    if episode is None:
        status = "missing"
    elif episode["status"] == "api_error":
        status = "api_error"
    else:
        status = "evaluated" if candidates else "empty"

    rank = answer = None
    if status == "evaluated":
        for index, candidate in enumerate(candidates, 1):
            matched = next((gold.label for gold in question.answers if gold.matches(candidate, mode)), None)
            if matched is not None:
                rank, answer = index, matched
                break
    return {
        "question": question.key,
        "tier": question.tier,
        "mode": mode,
        "status": status,
        "prediction_mode": episode.get("mode", "shared") if episode else None,
        "substrate_source": question.substrate_source,
        "n_routes": len(candidates),
        "latency_s": (episode or {}).get("usage", {}).get("latency_seconds", 0.0),
        "match_rank": rank,
        "matched_answer": answer,
    }


def hit_metrics(rows: list[dict], top_k: list[int]) -> dict[str, Any]:
    count = len(rows)
    evaluated = sum(row["status"] == "evaluated" for row in rows)
    hits_at_k = {
        k: sum(row["match_rank"] is not None and row["match_rank"] <= k for row in rows)
        for k in top_k
    }
    accuracy = {str(k): hits / count if count else None for k, hits in hits_at_k.items()}
    latencies = sorted(row["latency_s"] for row in rows if row.get("latency_s"))
    return {
        "questions": count,
        "eligible": count,
        "evaluated": evaluated,
        "missing": sum(row["status"] == "missing" for row in rows),
        "empty": sum(row["status"] == "empty" for row in rows),
        "api_errors": sum(row["status"] == "api_error" for row in rows),
        "substrate_full_fallback": sum(
            row["mode"] == "substrate" and row["substrate_source"] == "full_fallback" for row in rows
        ),
        "hits": {f"hit@top{k}": hits for k, hits in hits_at_k.items()},
        "topk_exact_accuracy": accuracy,
        **{f"hit@top{k}": accuracy[str(k)] for k in hits_at_k},
        "mrr": sum(1 / row["match_rank"] for row in rows if row["match_rank"]) / count if count else None,
        "solved_rate": evaluated / count if count else None,
        "failure_rate": (count - evaluated) / count if count else None,
        "avg_n_routes": sum(row["n_routes"] for row in rows) / count if count else None,
        "latency": {
            "mean": sum(latencies) / len(latencies) if latencies else 0.0,
            "p50": latencies[len(latencies) // 2] if latencies else 0.0,
            "p95": latencies[int(len(latencies) * 0.95)] if latencies else 0.0,
            "max": latencies[-1] if latencies else 0.0,
        },
    }


BENCHMARK_PROMPT = (
    "You are a one-step retrosynthesis agent. Use the available molecule and reaction-corpus "
    "tools as needed. Submit ranked predictions by calling emit_routes, with the most likely prediction "
    "first. Each prediction is a molecule/reaction tree with the target root, one reaction, and its "
    "precursor molecules. Set in_stock to false. You have at most {max_turns} turns. "
    "Reserve your last turn for emit_routes. Pass submission as a JSON object."
)


def question_prompt(target: str, top_k: int) -> str:
    return (
        f"Target product SMILES: {target}\n"
        f"Predict up to {top_k} distinct direct precursor sets in descending likelihood. "
        "Include the substrates and other reactant-side components participating in each candidate reaction."
    )


class BenchmarkToolClient:
    """Expose the existing molecule tools and capture ranked submissions for offline scoring."""

    def __init__(
        self,
        target: str,
        top_k: int,
        *,
        benchmark: Any = None,
        stock_id: str | None = None,
        pubchem_cache: dict[str, dict[str, Any]] | None = None,
        max_tool_calls: int = 32,
    ):
        self.benchmark = benchmark
        self.corpus = benchmark.corpus if benchmark is not None else "visible"
        if benchmark is None:
            self.session = RetroRouteSession(library=ReactionLibrary((), {}, ()))
            stock: Any = ()
            stock_id = "none"
        else:
            self.session = benchmark.session(
                max_tool_calls=max_tool_calls, pubchem_cache=pubchem_cache, toolset="full"
            )
            available = benchmark.store.stock_ids()
            if stock_id is None:
                stock_id = available[0] if available else "none"
            stock = benchmark.store.stock(stock_id) if stock_id in available else ()
        self.submission: Any = None
        task = RetroTask(
            task_id="benchmark", target_smiles=target, stock_id=stock_id, split="benchmark",
            max_depth=1, reference_routes=(),
        )
        self.session.reset(task, stock)
        names = BENCHMARK_TOOLS if benchmark is not None else (
            "inspect_molecule", "pubchem_lookup", "reaction_class_lookup"
        )
        self.handlers = {name: getattr(self.session, name) for name in names if name != "emit_routes"}
        self.top_k = top_k

    def openai_tools(self) -> list[dict[str, Any]]:
        tools = [{"type": "function", "function": tool_spec(name, self.corpus)} for name in self.handlers]
        emit = tool_spec("emit_routes", self.corpus)
        emit["parameters"]["properties"]["submission"]["properties"]["routes"]["maxItems"] = self.top_k
        return [*tools, {"type": "function", "function": emit}]

    def call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        if name == "emit_routes":
            if not self.session.done:
                self.submission = arguments.get("submission")
                self.session.done = True
            return ToolOutcome(name, {"submitted": True}, done=True, reward=0.0)
        try:
            result = self.handlers[name](**arguments)
        except (KeyError, TypeError, ValueError) as error:
            return ToolOutcome(name, {}, done=False, reward=None, error=str(error))
        return ToolOutcome(name, result, done=False, reward=None)
