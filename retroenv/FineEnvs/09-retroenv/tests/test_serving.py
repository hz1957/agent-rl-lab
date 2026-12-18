"""The serving index must hold exactly what the release-backed path computes at startup."""

from __future__ import annotations

import json
import shutil
import sqlite3

import pytest
from conftest import FIXTURE_RELEASE
from retroenv.benchmark import Benchmark
from retroenv.leakage import LeakageRules
from retroenv.reactions import iter_reactions
from retroenv.retrieval import PrecedentIndex, StockIndex
from retroenv.serving import (
    ALL_PRECEDENTS_FILE,
    INDEX_FILE,
    AllPrecedentsIndex,
    ServingIndex,
    build_all_precedents,
    build_index,
    describe_all_precedents,
)
from retroenv.store import TaskStore, load_stock
from retroenv.verifier import RouteVerifier, known_routes_submission

STOCK_ID = "paroutes-archive-leaves"


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """The fixture release plus its serving index, laid out as prepare.py leaves it."""
    root = tmp_path_factory.mktemp("prepared")
    shutil.copytree(FIXTURE_RELEASE, root, dirs_exist_ok=True)
    described = build_index(FIXTURE_RELEASE, root / "serving")
    return root, described


@pytest.fixture(scope="module")
def index(prepared):
    root, _ = prepared
    return ServingIndex(root / "serving" / INDEX_FILE)


@pytest.fixture(scope="module")
def all_artifact(prepared):
    root, _ = prepared
    return root, build_all_precedents(FIXTURE_RELEASE, root / "serving")


def test_index_describes_every_split(prepared):
    _, described = prepared
    json_store = TaskStore(FIXTURE_RELEASE / "tasks-private", FIXTURE_RELEASE / "stocks")
    assert set(described["splits"]) == set(json_store.splits())
    for split, info in described["splits"].items():
        assert info["tasks"] == len(json_store.tasks(split))
    assert described["stocks"] == {STOCK_ID: len(load_stock(FIXTURE_RELEASE / "stocks" / f"{STOCK_ID}.smi"))}
    assert len(described["sha256"]) == 64


def test_tasks_match_the_release_rows(index):
    json_store = TaskStore(FIXTURE_RELEASE / "tasks-private", FIXTURE_RELEASE / "stocks")
    store = index.task_store()
    assert store.splits() == json_store.splits()
    for split in json_store.splits():
        expected, served = json_store.tasks(split), store.tasks(split)
        assert len(served) == len(expected)
        assert [t.to_dict() for t in served] == [t.to_dict() for t in expected]
        assert [served[i].to_dict() for i in range(len(served))] == [t.to_dict() for t in expected]
        assert served[-1].task_id == expected[-1].task_id
        last = expected[-1]
        assert store.position(split, last.task_id) == len(expected) - 1
        assert store.find(last.task_id).to_dict() == last.to_dict()
    with pytest.raises(IndexError):
        store.tasks(json_store.splits()[0])[10_000]
    with pytest.raises(KeyError):
        store.tasks("no-such-split")


def test_stock_matches_a_fresh_index(index):
    fresh = StockIndex(load_stock(FIXTURE_RELEASE / "stocks" / f"{STOCK_ID}.smi"))
    served = index.stock_index(STOCK_ID)
    assert served.smiles == fresh.smiles
    queries = [
        ("exact", fresh.smiles[0]),
        ("exact", "C"),
        ("similarity", fresh.smiles[3]),
        ("class", "amine"),
        ("substructure", "c1ccccc1"),
        ("inchikey", fresh.inchikey(fresh.smiles[5])),
    ]
    for mode, query in queries:
        assert served.retrieve(query, mode=mode, limit=20) == fresh.retrieve(query, mode=mode, limit=20), mode


def test_precedents_match_a_fresh_index(index):
    manifest = json.loads((FIXTURE_RELEASE / "manifest.json").read_text())
    rules = LeakageRules.from_manifest(manifest)
    fresh = PrecedentIndex(iter_reactions(FIXTURE_RELEASE / "library" / "reactions.jsonl.gz"), rules)
    served = index.precedents(rules)
    assert served.records == fresh.records
    store = TaskStore(FIXTURE_RELEASE / "tasks-private", FIXTURE_RELEASE / "stocks")
    train = store.tasks("train")
    for task in [None, *train[:3]]:
        for product in [r.product for r in fresh.records[:6]]:
            for reaction_class in ("", fresh.records[0].reaction_class):
                expected = fresh.search(task=task, product_smiles=product, reaction_class=reaction_class, limit=20)
                assert (
                    served.search(task=task, product_smiles=product, reaction_class=reaction_class, limit=20)
                    == expected
                )


def test_benchmark_scores_identically_from_the_index(prepared):
    root, _ = prepared
    from_release = Benchmark.load(FIXTURE_RELEASE)
    from_index = Benchmark.load(root)
    assert from_index.store.splits() == from_release.store.splits()
    verifier = RouteVerifier(from_release.library)
    for split in from_release.store.splits():
        for task in from_release.store.tasks(split):
            served = from_index.store.tasks(split)[from_index.store.position(split, task.task_id)]
            stock = from_index.store.stock(task.stock_id)
            assert stock == from_release.store.stock(task.stock_id)
            submission = known_routes_submission(task, stock)
            assert (
                RouteVerifier(from_index.library).score_submission(served, submission, stock).to_dict()
                == verifier.score_submission(task, submission, from_release.store.stock(task.stock_id)).to_dict()
            )


def test_another_rdkit_rebuilds_instead_of_trusting_the_index(prepared, tmp_path):
    root, _ = prepared
    copy = tmp_path / INDEX_FILE
    shutil.copy2(root / "serving" / INDEX_FILE, copy)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE meta SET value = '0.0.0' WHERE key = 'rdkit_version'")
    index = ServingIndex(copy)
    assert not index.rdkit_matches
    rules = LeakageRules.from_manifest(json.loads((FIXTURE_RELEASE / "manifest.json").read_text()))
    reactions = FIXTURE_RELEASE / "library" / "reactions.jsonl.gz"
    assert index.precedents(rules, reactions).records == PrecedentIndex(iter_reactions(reactions), rules).records
    assert (
        index.stock_index(STOCK_ID).smiles
        == StockIndex(load_stock(FIXTURE_RELEASE / "stocks" / f"{STOCK_ID}.smi")).smiles
    )
    with pytest.raises(ValueError, match="RDKit differs"):
        index.precedents(rules)


def test_unknown_index_version_is_refused(prepared, tmp_path):
    root, _ = prepared
    copy = tmp_path / INDEX_FILE
    shutil.copy2(root / "serving" / INDEX_FILE, copy)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE meta SET value = '99' WHERE key = 'index_version'")
    with pytest.raises(ValueError, match="index version"):
        ServingIndex(copy)


def test_the_all_corpus_is_rebuilt_from_reactions_and_matches_a_fresh_index(prepared):
    root, _ = prepared
    manifest = json.loads((FIXTURE_RELEASE / "manifest.json").read_text())
    rules = LeakageRules.from_manifest(manifest)
    reactions = FIXTURE_RELEASE / "library" / "reactions.jsonl.gz"
    index = ServingIndex(root / "serving" / INDEX_FILE)
    fresh = PrecedentIndex(iter_reactions(reactions), rules, corpus="all")
    served = index.precedents(rules, reactions, corpus="all")
    assert served.corpus == "all"
    assert served.records == fresh.records
    assert len(served.records) > len(index.precedents(rules).records)
    with pytest.raises(ValueError, match="release's reactions"):
        index.precedents(rules, corpus="all")


def test_benchmark_load_honors_the_corpus(prepared):
    root, _ = prepared
    hidden = Benchmark.load(FIXTURE_RELEASE, corpus="all")
    assert hidden.corpus == "all" and hidden.precedents.corpus == "all"
    assert hidden.precedents.records == Benchmark.load(root, corpus="all").precedents.records
    visible = Benchmark.load(root)
    assert visible.corpus == "visible"
    assert len(hidden.precedents.records) > len(visible.precedents.records)
    hidden_session = hidden.session()
    hidden_session.reset(hidden.store.tasks("test_id")[0], hidden.store.stock(STOCK_ID))
    visible_session = visible.session()
    visible_session.reset(visible.store.tasks("test_id")[0], visible.store.stock(STOCK_ID))
    assert hidden_session.corpus == "all" and visible_session.corpus == "visible"
    with pytest.raises(ValueError, match="unknown corpus"):
        Benchmark.load(root, corpus="everything")


def test_all_corpus_artifact_matches_a_fresh_index(all_artifact):
    root, described = all_artifact
    manifest = json.loads((FIXTURE_RELEASE / "manifest.json").read_text())
    rules = LeakageRules.from_manifest(manifest)
    reactions = FIXTURE_RELEASE / "library" / "reactions.jsonl.gz"
    fresh = PrecedentIndex(iter_reactions(reactions), rules, corpus="all")
    artifact = AllPrecedentsIndex(root / "serving" / ALL_PRECEDENTS_FILE)
    served = artifact.precedents(rules)
    assert served.corpus == "all"
    assert served.records == fresh.records
    assert described == describe_all_precedents(root / "serving" / ALL_PRECEDENTS_FILE)
    assert described["precedents"] == len(fresh.records)
    assert described["corpus"] == "all"
    assert len(described["sha256"]) == 64
    assert len(served.records) > len(ServingIndex(root / "serving" / INDEX_FILE).precedents(rules).records)
    train = TaskStore(FIXTURE_RELEASE / "tasks-private", FIXTURE_RELEASE / "stocks").tasks("train")
    for task in [None, *train[:3]]:
        for product in [r.product for r in fresh.records[:6]]:
            assert artifact.precedents(rules).search(
                task=task, product_smiles=product, reaction_class="", limit=20
            ) == fresh.search(task=task, product_smiles=product, reaction_class="", limit=20)


def test_benchmark_load_reads_the_all_corpus_artifact_without_rebuilding(all_artifact, tmp_path, monkeypatch):
    root, _ = all_artifact
    import retroenv.benchmark as benchmark_module

    def fail(*args, **kwargs):
        raise AssertionError("PrecedentIndex was rebuilt instead of reading the artifact")

    expected = Benchmark.load(FIXTURE_RELEASE, corpus="all").precedents.records
    monkeypatch.setattr(benchmark_module, "PrecedentIndex", fail)
    loaded = Benchmark.load(root, corpus="all")
    assert loaded.corpus == "all" and loaded.precedents.corpus == "all"
    assert loaded.precedents.records == expected

    # The artifact is enough on its own: no serving.sqlite is needed for a corpus="all" run.
    loose = tmp_path / "loose"
    shutil.copytree(FIXTURE_RELEASE, loose, dirs_exist_ok=True)
    (loose / "serving").mkdir(exist_ok=True)
    shutil.copy2(root / "serving" / ALL_PRECEDENTS_FILE, loose / "serving" / ALL_PRECEDENTS_FILE)
    assert Benchmark.load(loose, corpus="all").precedents.records == loaded.precedents.records
    # Without the artifact, the all corpus still falls back to a rebuild.
    (loose / "serving" / ALL_PRECEDENTS_FILE).unlink()
    monkeypatch.undo()
    assert Benchmark.load(loose, corpus="all").precedents.corpus == "all"


def test_all_corpus_artifact_without_checksums_json(tmp_path):
    release = tmp_path / "release"
    shutil.copytree(FIXTURE_RELEASE, release, dirs_exist_ok=True)
    (release / "checksums.json").unlink()
    described = build_all_precedents(release, release / "serving")
    assert described["release_checksums_sha256"] is None
    assert AllPrecedentsIndex(release / "serving" / ALL_PRECEDENTS_FILE).precedents(
        LeakageRules.from_manifest(json.loads((release / "manifest.json").read_text()))
    ).corpus == "all"


def test_all_corpus_artifact_with_another_rdkit_rebuilds(all_artifact, tmp_path):
    root, _ = all_artifact
    copy = tmp_path / ALL_PRECEDENTS_FILE
    shutil.copy2(root / "serving" / ALL_PRECEDENTS_FILE, copy)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE meta SET value = '0.0.0' WHERE key = 'rdkit_version'")
    artifact = AllPrecedentsIndex(copy)
    assert not artifact.rdkit_matches
    rules = LeakageRules.from_manifest(json.loads((FIXTURE_RELEASE / "manifest.json").read_text()))
    reactions = FIXTURE_RELEASE / "library" / "reactions.jsonl.gz"
    fresh = PrecedentIndex(iter_reactions(reactions), rules, corpus="all")
    assert artifact.precedents(rules, reactions).records == fresh.records
    with pytest.raises(ValueError, match="RDKit differs"):
        artifact.precedents(rules)


def test_all_corpus_artifact_refuses_unknown_version_or_corpus(all_artifact, tmp_path):
    root, _ = all_artifact
    copy = tmp_path / ALL_PRECEDENTS_FILE
    shutil.copy2(root / "serving" / ALL_PRECEDENTS_FILE, copy)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE meta SET value = '99' WHERE key = 'index_version'")
    with pytest.raises(ValueError, match="index version"):
        AllPrecedentsIndex(copy)
    shutil.copy2(root / "serving" / ALL_PRECEDENTS_FILE, copy)
    with sqlite3.connect(copy) as db:
        db.execute("UPDATE meta SET value = 'visible' WHERE key = 'corpus'")
    with pytest.raises(ValueError, match="expected 'all'"):
        AllPrecedentsIndex(copy)
