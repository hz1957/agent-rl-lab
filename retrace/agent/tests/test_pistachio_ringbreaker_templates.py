"""Tests for the Pistachio Ringbreaker template loader."""

import gzip
import json

import tools.builtins.template_library as tl


def _write_templates(root, entries):
    path = root / "pistachio_ringbreaker"
    path.mkdir(parents=True)
    with gzip.open(
        path / "retro.templates.pistachio_ringbreaker.json.gz",
        "wt",
        encoding="utf-8",
    ) as handle:
        json.dump(entries, handle)


def test_pistachio_ringbreaker_loads_valid_reaction_smarts(tmp_path):
    _write_templates(
        tmp_path,
        [
            {
                "index": 7,
                "reaction_smarts": "[C:1]1[O:2]1>>[C:1](O)[O:2]",
                "intra_only": True,
                "dimer_only": False,
                "_id": "abc",
            },
            {
                "reaction_smarts": "[C:1][N:2]>>[C:1].[N:2]",
                "_id": "fallback-id",
            },
            {"index": 8, "reaction_smarts": "not-a-reaction"},
            {"index": 9},
            "not-a-dict",
        ],
    )

    previous = tl.get_dataset_dir()
    try:
        tl.set_dataset_dir(str(tmp_path))
        templates, sources = tl.load_all_templates()
    finally:
        tl.set_dataset_dir(str(previous) if previous is not None else None)

    assert templates == [
        "[C:1]1[O:2]1>>[C:1](O)[O:2]",
        "[C:1][N:2]>>[C:1].[N:2]",
    ]
    assert sources == [
        "PistachioRingbreaker:7",
        "PistachioRingbreaker:fallback-id",
    ]
    assert all(tl.classify_source(source) == "organic" for source in sources)
