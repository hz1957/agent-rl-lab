"""Pure request/decoding helpers for the local RxNGraphormer HTTP service."""
import pytest

from services.rxngraphormer_service import (
    MODEL_NAME,
    RequestError,
    beam_settings,
    build_prediction_entries,
    decode_token_ids,
    parse_single_step_payload,
)


def test_parse_rextrace_payload_and_defaults():
    parsed = parse_single_step_payload({
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "savedOptions": {"topk": 5, "oneStepModel": ["RxNGormer (USPTO-Full)"]},
    })
    assert parsed == {
        "smiles": "CC(=O)Oc1ccccc1C(=O)O", "topk": 5, "model": MODEL_NAME,
    }
    assert parse_single_step_payload({"smiles": "CCO"})["topk"] == 10
    assert parse_single_step_payload({"smiles": "CCO", "savedOptions": {"topk": 999}})["topk"] == 200
    assert parse_single_step_payload({"smiles": "CCO", "savedOptions": {
        "oneStepModel": "rxngraphormer",
    }})["model"] == MODEL_NAME


@pytest.mark.parametrize("payload,status,match", [
    ([], 400, "JSON object"),
    ({}, 400, "smiles"),
    ({"smiles": "   "}, 400, "smiles"),
    ({"smiles": "CCO", "savedOptions": []}, 400, "savedOptions"),
    ({"smiles": "CCO", "savedOptions": {"topk": 0}}, 400, "topk"),
    ({"smiles": "CCO", "savedOptions": {"topk": True}}, 400, "topk"),
    ({"smiles": "CCO", "savedOptions": {"oneStepModel": ["ChemBart"]}}, 400, "unsupported model"),
])
def test_parse_rejects_invalid_payload(payload, status, match):
    with pytest.raises(RequestError, match=match) as error:
        parse_single_step_payload(payload)
    assert error.value.status_code == status


def test_decode_matches_upstream_eval_convention():
    vocab_rev = ["_PAD", "_UNK", "_SOS", "_EOS", "C", "C(", "=", "O", ".", "c1ccccc1"]
    ids = [2, 4, 5, 6, 7, 0, 3]  # _SOS C C( = O <pad> _EOS
    assert decode_token_ids(ids, vocab_rev) == "CC(=O"
    assert decode_token_ids([2, 4, 7, 99, 3], vocab_rev) == "CO"


def test_build_entries_filters_dedups_and_aligns_scores():
    vocab_rev = ["_PAD", "_UNK", "_SOS", "_EOS", "C", "=", "O", "N", "."]
    # Token sequences decode to C=O, duplicate C=O, invalid C=, and C.N.
    raw_predictions = [[[2, 4, 5, 6, 3], [2, 4, 5, 6, 3], [2, 4, 5, 3], [2, 4, 8, 7, 3]]]
    raw_scores = [[-1.5, -2.0, -0.5, -3.25]]

    def validator(smiles):
        return smiles if smiles != "C=" else None

    entries = build_prediction_entries(
        raw_predictions, raw_scores, vocab_rev, max_items=10, validator=validator,
    )
    assert entries == [
        {"reactants": "C=O", "score": -1.5},
        {"reactants": "C.N", "score": -3.25},
    ]
    assert build_prediction_entries(
        raw_predictions, raw_scores, vocab_rev, max_items=1, validator=validator,
    ) == [{"reactants": "C=O", "score": -1.5}]


def test_beam_settings_caps_and_scales():
    assert beam_settings(5, 20) == (5, 5)
    assert beam_settings(200, 20) == (20, 20)
    assert beam_settings(1, 20) == (1, 1)
