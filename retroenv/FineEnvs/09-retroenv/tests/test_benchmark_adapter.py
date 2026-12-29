"""Regression tests for role labels, alternative answers, and ranking."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from eval import benchmark_adapter as adapter
from eval import benchmark_chem, run_benchmarks


def fixture_file(tmp_path):
    row = {
        "entry_id": "example", "step_index": 1, "is_final_step": True,
        "product_canonical": "CCO",
        "reactants_canonical": ["C=C", "O", "[Na+].[Cl-]", "O"],
        "reactant_details": [
            {"smiles": "C=C", "role": "substrate"},
            {"smiles": "O", "role": "reagent"},
            {"smiles": "[Na+].[Cl-]", "role": "catalyst"},
        ],
    }
    path = tmp_path / "tier2.json"
    path.write_text(json.dumps({
        "schema_version": 2, "reactions": [row], "alternatives": {"example": [{
            "id": "alt", "review": {"status": "pending"},
            "preceding_steps": [{"product": "O=CC", "reactants": ["CO"], "reagents": ["Cl"]}],
            "final_step": {"product": "OCC", "reactants": ["CC=O"], "reagents": ["O"]},
        }]},
    }), encoding="utf-8")
    return path


def tree(precursors, product="CCO"):
    return {
        "type": "mol", "smiles": product, "in_stock": False,
        "children": [{
            "type": "reaction", "children": [
                {"type": "mol", "smiles": molecule, "in_stock": False, "children": []} for molecule in precursors
            ],
        }],
    }


def episode(*routes):
    return {"status": "evaluated", "submission": {"routes": list(routes)}}


def test_all_matches_exactly_and_substrate_allows_extras(tmp_path):
    path = fixture_file(tmp_path)
    (question,), notes = adapter.load_questions([path])
    assert not notes
    assert question.substrate_source == "labelled"
    full = episode(tree(["[Cl-].[Na+]", "C=C", "O", "O"]))
    assert adapter.score_question(question, "all", full)["matched_answer"] == "primary"
    with_extra = episode(tree(["[Cl-].[Na+]", "C=C", "O", "N"]))
    assert adapter.score_question(question, "all", with_extra)["match_rank"] is None
    assert adapter.score_question(question, "substrate", with_extra)["match_rank"] == 1
    without_substrate = episode(tree(["[Cl-].[Na+]", "O"]))
    assert adapter.score_question(question, "substrate", without_substrate)["match_rank"] is None


def test_reference_requires_substrates_and_only_allows_auxiliaries_for_the_matching_answer(tmp_path):
    path = fixture_file(tmp_path)
    data = json.loads(path.read_text())
    row = data["reactions"][0]
    row["conditions"] = {"solvents": [{"name": "isopropanol", "smiles": "CC(C)O"}]}
    row["reactant_details"].append({"smiles": "CCN", "role": "base"})
    path.write_text(json.dumps(data), encoding="utf-8")
    sidecar = path.with_name("reference_auxiliaries.json")
    sidecar.write_text(json.dumps({"tier2/example/1": {"allowed_auxiliaries": ["CO", "[Pd]"]}}), encoding="utf-8")
    (question,), _ = adapter.load_questions([path])

    wrong_solvent = tree(["C=C", "C", "[Pd]"])
    allowed = tree(["C=C", "OC", "[Pd]", "CC(C)O", "CCN"])
    score = adapter.score_question(question, "reference", episode(wrong_solvent, allowed))
    assert score["match_rank"] == 2
    assert score["matched_answer"] == "primary"
    assert adapter.score_question(question, "reference", episode(tree(["C=C"])))["match_rank"] == 1
    assert adapter.score_question(question, "reference", episode(tree(["[Pd]", "O"])))["match_rank"] is None

    alternative_with_primary_auxiliary = tree(["CC=O", "[Pd]"])
    assert adapter.score_question(question, "reference", episode(alternative_with_primary_auxiliary))["match_rank"] is None
    assert adapter.score_question(question, "reference", episode(tree(["CC=O", "O"])))["matched_answer"] == "alt"


def test_alternative_accepts_final_inputs_and_multistep_leaves(tmp_path):
    path = fixture_file(tmp_path)
    data = json.loads(path.read_text())
    data["reactions"].insert(0, {
        "entry_id": "example", "step_index": 0, "product_canonical": "CC=O",
        "reactants_canonical": ["CO", "Cl"],
    })
    path.write_text(json.dumps(data), encoding="utf-8")
    (earlier, question), notes = adapter.load_questions([path])
    assert not notes
    assert [answer.label for answer in earlier.answers] == ["primary"]
    one_step = tree(["CC=O", "O"])
    full_route = tree(["CC=O", "O"])
    full_route["children"][0]["children"][0] = tree(["CO", "Cl"], product="CC=O")
    for route in (one_step, full_route):
        for mode in adapter.MODES:
            assert adapter.score_question(question, mode, episode(route))["matched_answer"] == "alt"
    assert adapter.score_question(question, "substrate", episode(tree(["CO", "N"])))["matched_answer"] == "alt"
    assert adapter.score_question(question, "all", episode(tree(["CO", "N"])))["match_rank"] is None


def test_ambiguous_roles_use_reagent_library_and_fall_back_to_full_match(tmp_path):
    legacy = tmp_path / "tier0b.json"
    legacy.write_text(json.dumps([
        {
            "entry_id": "example", "step_index": 1, "reaction_smiles": "C=C.O>>CCO",
            "reactant_details": [{"smiles": value, "role": "substrate_or_reagent"} for value in ("C=C", "O")],
        },
        {
            "entry_id": "example", "step_index": 2, "reaction_smiles": "O.F>>OF", "is_final_step": True,
            "reactant_details": [{"smiles": value, "role": "substrate_or_reagent"} for value in ("O", "F")],
        },
    ]), encoding="utf-8")
    (inferred, fallback), _ = adapter.load_questions([legacy])
    assert inferred.substrate_source == "inferred"
    assert inferred.answers[0].substrates == {"C=C"}
    assert fallback.substrate_source == "full_fallback"
    assert adapter.score_question(fallback, "substrate", episode(tree(["O"], product="OF")))["match_rank"] is None
    assert adapter.score_question(fallback, "substrate", episode(tree(["F", "O"], product="OF")))["match_rank"] == 1
    assert adapter.score_question(fallback, "reference", episode(tree(["O"], product="OF")))["match_rank"] is None
    assert adapter.score_question(fallback, "reference", episode(tree(["F", "O"], product="OF")))["match_rank"] == 1
    assert adapter.load_questions([legacy], "final")[0] == [fallback]


def test_molecular_equivalence_uses_full_inchikey_and_unparseable_fallback():
    assert benchmark_chem.same_molecule("OCC", "CCO")
    assert benchmark_chem.same_molecule("NCC(=O)O", "[NH3+]CC(=O)[O-]")
    assert not benchmark_chem.same_molecule("C[C@H](O)F", "C[C@@H](O)F")
    assert benchmark_chem.same_molecule(" invalid token ", "invalid token")
    assert not benchmark_chem.same_molecule(" invalid token ", "O")


@pytest.mark.parametrize(("bonded", "ionic"), [
    ("[NaH]", "[H-].[Na+]"),
    ("[Na+][H-]", "[H-].[Na+]"),
    ("O[Na]", "[Na+].[OH-]"),
    ("[Na]OC", "C[O-].[Na+]"),
    ("FC(F)(F)CO[Na]", "[Na+].[O-]CC(F)(F)F"),
    ("O=C(O[K])O[K]", "[K+].[K+].O=C([O-])[O-]"),
    ("[Li]I", "[Li+].[I-]"),
    ("[Na+][BH4-]", "[BH4-].[Na+]"),
    ("[2H][23Na]", "[2H-].[23Na+]"),
])
def test_precursor_sets_match_bonded_and_ionic_salt_notation(bonded, ionic):
    assert benchmark_chem.set_equivalent(benchmark_chem.components([bonded]), benchmark_chem.components([ionic]))


@pytest.mark.parametrize(("left", "right"), [
    ("[NaH]", "O=[NaH]"),
    ("[Na]", "[Na+]"),
    ("O[Na]", "[Na+].O"),
    ("CO[Na+]", "C[O-].[Na+]"),
    ("CO[Na]", "C[O-].[K+]"),
    ("[2H][Na]", "[H-].[Na+]"),
])
def test_precursor_sets_preserve_distinct_species(left, right):
    assert not benchmark_chem.set_equivalent(benchmark_chem.components([left]), benchmark_chem.components([right]))


def test_all_scores_sodium_hydride_at_its_submitted_rank(tmp_path):
    path = fixture_file(tmp_path)
    data = json.loads(path.read_text())
    data["reactions"][0]["reactants_canonical"] = ["C=C", "[H-]", "[Na+]"]
    data["reactions"][0]["reactant_details"] = [
        {"smiles": "C=C", "role": "substrate"},
        {"smiles": "[H-].[Na+]", "role": "base"},
    ]
    path.write_text(json.dumps(data), encoding="utf-8")
    (question,), _ = adapter.load_questions([path])
    prediction = episode(tree(["C=C", "[H-]"]), tree(["C=C", "[NaH]"]))
    assert adapter.score_question(question, "all", prediction)["match_rank"] == 2
    assert adapter.score_question(question, "substrate", prediction)["match_rank"] == 1


def test_hit_at_k_preserves_rank_and_counts_missing_predictions(tmp_path):
    (question,), _ = adapter.load_questions([fixture_file(tmp_path)])
    prediction = episode(
        tree(["CO"]),
        tree(["CC=O", "O"], product="CCN"),
        tree(["O", "CC=O"]),
    )
    score = adapter.score_question(question, "all", prediction)
    assert score["match_rank"] == 3
    assert score["matched_answer"] == "alt"
    rows = [
        score,
        adapter.score_question(question, "all", None),
        adapter.score_question(question, "all", episode()),
        adapter.score_question(question, "all", {"status": "api_error"}),
    ]
    metrics = adapter.hit_metrics(rows, [1, 3])
    assert metrics["questions"] == 4
    assert metrics["missing"] == metrics["empty"] == metrics["api_errors"] == 1
    assert metrics["topk_exact_accuracy"] == {"1": 0, "3": 0.25}
    assert metrics["hit@top3"] == 0.25
    assert metrics["solved_rate"] == 0.25
    assert metrics["mrr"] == (1 / 3) / 4


def test_cli_shares_one_prediction_and_rescores_without_model_calls(tmp_path, monkeypatch, capsys):
    benchmark = fixture_file(tmp_path)
    output = tmp_path / "run"
    requests = []

    def create(**request):
        requests.append(request)
        user = request["messages"][1]["content"]
        assert "CCO" in user
        assert "CC=O" not in user
        emit = next(tool["function"] for tool in request["tools"] if tool["function"]["name"] == "emit_routes")
        assert emit["parameters"]["properties"]["submission"]["properties"]["routes"]["maxItems"] == 10
        return ChatCompletion.model_validate({
            "id": "test", "object": "chat.completion", "created": 1, "model": "stub",
            "usage": {"prompt_tokens": 22, "completion_tokens": 13, "total_tokens": 35},
            "choices": [{
                "index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "tool_calls": [{
                        "id": "terminal", "type": "function", "function": {
                            "name": "emit_routes",
                            "arguments": json.dumps({"submission": {"routes": [tree(["O", "C=C"])]}}),
                        },
                    }],
                },
            }],
        })

    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: Client())
    monkeypatch.setattr(run_benchmarks, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("RETROENV_MODEL_API_KEY", "test")
    run_args = [
        "run_benchmarks.py", "run", "--benchmark", str(benchmark), "--mode", "both",
        "--model", "stub", "--endpoint", "https://example.test/v1", "--output", str(output),
    ]
    monkeypatch.setattr(sys, "argv", run_args)
    assert run_benchmarks.main() == 0
    initial = json.loads((output / "summary.json").read_text())["metrics"]
    assert initial["all"]["overall"]["hit@top10"] == 0
    assert initial["substrate"]["overall"]["hit@top1"] == 1
    run_args[run_args.index("--mode") + 1] = "all"
    assert run_benchmarks.main() == 0
    assert len(requests) == 1
    assert len(list((output / "episodes").glob("*.json"))) == 1
    logged = capsys.readouterr().err.splitlines()
    assert logged.count("tier2/example/1 tokens status=evaluated prompt_tokens=22 completion_tokens=13 total_tokens=35") == 1

    monkeypatch.setattr(sys, "argv", [
        "run_benchmarks.py", "score", "--output", str(output), "--mode", "substrate", "--top-k", "1", "3",
    ])
    assert run_benchmarks.main() == 0
    assert len(requests) == 1
    metrics = json.loads((output / "summary.json").read_text())["metrics"]
    assert list(metrics) == ["substrate"]
    assert metrics["substrate"]["overall"]["hit@top3"] == 1

    report_dir = output / "reference"
    monkeypatch.setattr(sys, "argv", [
        "run_benchmarks.py", "score", "--output", str(output), "--mode", "reference", "--top-k", "3",
        "--report-dir", str(report_dir),
    ])
    assert run_benchmarks.main() == 0
    assert len(requests) == 1
    reference = json.loads((report_dir / "summary.json").read_text())
    assert reference["metrics"]["reference"]["overall"]["hit@top3"] == 1
    assert reference["reference_auxiliaries"] == []
    assert json.loads((output / "summary.json").read_text())["metrics"] == metrics


def test_benchmark_client_exposes_the_release_tools_and_corpus():
    from conftest import FIXTURE_RELEASE
    from retroenv.benchmark import Benchmark

    benchmark = Benchmark.load(FIXTURE_RELEASE, corpus="all")
    client = adapter.BenchmarkToolClient("CCO", 3, benchmark=benchmark)
    tools = client.openai_tools()
    names = [tool["function"]["name"] for tool in tools]
    assert names == list(adapter.BENCHMARK_TOOLS)
    assert client.corpus == "all" and client.session.corpus == "all"
    descriptions = json.dumps(tools)
    assert "train-visible" not in descriptions and "full-corpus" in descriptions
    outcome = client.call("stock_retrieve", {"query": "CCO", "mode": "exact"})
    assert outcome.error is not None


def test_benchmark_client_without_a_release_keeps_the_three_basic_tools():
    client = adapter.BenchmarkToolClient("CCO", 3)
    names = [tool["function"]["name"] for tool in client.openai_tools()]
    assert names == ["inspect_molecule", "pubchem_lookup", "reaction_class_lookup", "emit_routes"]
    assert client.call("stock_retrieve", {"query": "CCO"}) .error is not None


def test_cli_records_the_release_corpus_and_exposes_its_tools(tmp_path, monkeypatch):
    from conftest import FIXTURE_RELEASE

    benchmark_file = fixture_file(tmp_path)
    output = tmp_path / "run"
    seen = []

    def create(**request):
        seen.append(request)
        return ChatCompletion.model_validate({
            "id": "test", "object": "chat.completion", "created": 1, "model": "stub",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "choices": [{
                "index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "tool_calls": [{
                        "id": "terminal", "type": "function", "function": {
                            "name": "emit_routes",
                            "arguments": json.dumps({"submission": {"routes": [tree(["O", "C=C"])]}}),
                        },
                    }],
                },
            }],
        })

    class Client:
        chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: Client())
    monkeypatch.setattr(run_benchmarks, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("RETROENV_MODEL_API_KEY", "test")
    monkeypatch.setattr(sys, "argv", [
        "run_benchmarks.py", "run", "--benchmark", str(benchmark_file), "--mode", "all",
        "--model", "stub", "--endpoint", "https://example.test/v1", "--output", str(output),
        "--benchmark-dir", str(FIXTURE_RELEASE), "--corpus", "all",
    ])
    assert run_benchmarks.main() == 0
    identity = json.loads((output / "identity.json").read_text())
    assert identity["corpus"] == "all"
    assert identity["benchmark_dir"] == str(FIXTURE_RELEASE.resolve())
    summary = json.loads((output / "summary.json").read_text())
    assert summary["corpus"] == "all"
    assert summary["benchmark_dir"] == str(FIXTURE_RELEASE.resolve())
    tools = seen[0]["tools"]
    names = [tool["function"]["name"] for tool in tools]
    assert "stock_retrieve" not in names and "reaction_precedent_search" in names
    assert len(names) == 6
    assert "train-visible" not in json.dumps(tools)
