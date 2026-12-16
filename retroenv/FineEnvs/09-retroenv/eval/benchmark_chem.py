"""Molecular and substrate matching rules shared with the reference benchmark."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase

Species = frozenset[str]
BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "benchmarks"
REAGENT_SOURCES = tuple(BENCHMARK_DIR / name for name in ("tier1_reactions.json", "tier2_gold.json"))
REAGENT_ROLES = {"reagent", "base", "catalyst", "solvent", "acid", "counterion_source", "reductant", "oxidant", "additive"}

# Common auxiliaries from the reference reader's Tier 0b role heuristic.
COMMON_REAGENTS = {
    # Inorganic ions and salts.
    "[Na+]", "[K+]", "[Li+]", "[NH4+]", "[Cl-]", "[Br-]", "[I-]", "[F-]",
    "[OH-]", "[H-]", "[O-]", "[Al+3]", "[Cu+]", "[Cu+2]", "[Zn+2]", "[Mg+2]",
    "[Ca+2]", "[Fe+3]", "[Cs+]", "[Rb+]", "[Ba+2]",
    # Small molecules, gases, and solvents.
    "O", "[H][H]", "O=C=O", "N#N", "Cl", "Br", "I", "F",
    "O=C([O-])[O-]", "O=C(O)O", "C[O-]", "CC[O-]", "CC(=O)[O-]",
    "O=S(=O)(O)O", "O=S(=O)(=O)O", "ClS(O)(=O)=O", "O=[N+]([O-])O",
    "O=C(Cl)Cl", "O=C(Cl)C(=O)Cl", "NN", "N#C[Si](C)(C)C", "N#[C-]",
    # Organic bases and nucleophiles.
    "CCN(CC)CC", "CCN(C(C)C)C(C)C", "CN(C)C", "c1ccncc1", "c1c[nH]cn1",
    "c1cc[nH]c1", "N1CCCCC1", "C1CCNCC1", "N", "C(N)(C)C",
    # Sulfonyl, acyl, and silyl reagents.
    "CS(=O)(=O)Cl", "Cc1ccc(S(=O)(=O)Cl)cc1", "C[Si](C)(C)Cl",
    "CC(C)(C)[Si](C)(C)Cl", "CC(C)(C)[SiH2]Cl", "COC(=O)Cl", "CCOC(=O)Cl",
    "O=C(Cl)C(Cl)(Cl)Cl", "ClP(Cl)(Cl)(Cl)Cl",
    # Reducing and organometallic reagents.
    "[Li][CH2]CCC", "[Li]CC", "[Mg]Br", "[Mg]Cl", "N#[C][Cu]", "C[Si](C)(C)[Li]",
    "[Li][CH](C)CC",
    # Cyanuric chloride in the Tier 0b amide-coupling example.
    "Clc1nc(Cl)nc(Cl)n1",
}


@lru_cache(maxsize=16384)
def canonical(smiles: str) -> str | None:
    if not smiles:
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol) if mol is not None else None
    except Exception:
        return None


@lru_cache(maxsize=16384)
def inchikey(smiles: str) -> str | None:
    if not smiles:
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToInchiKey(mol) if mol is not None else None
    except Exception:
        return None


def same_molecule(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return False
    left_canon, right_canon = canonical(left), canonical(right)
    if left_canon is not None and left_canon == right_canon:
        return True
    left_key, right_key = inchikey(left), inchikey(right)
    if left_key is not None and left_key == right_key:
        return True
    return left_canon is None and right_canon is None and left.strip() == right.strip()


def components(values: list[str]) -> Species:
    return frozenset(part.strip() for value in values for part in str(value).split(".") if part.strip())


def covers(required: Species, predicted: Species) -> bool:
    return bool(required) and all(any(same_molecule(r, p) for p in predicted) for r in required)


def set_equivalent(truth: Species, predicted: Species) -> bool:
    return covers(truth, predicted) and covers(predicted, truth)


@lru_cache(maxsize=1)
def reagent_library() -> Species:
    """Use the packaged Tier 1/2 roles and fixed auxiliary list for ambiguous labels."""
    classified = set()
    for path in REAGENT_SOURCES:
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = (document.get("reactions") or []) if isinstance(document, dict) else document
        for row in rows:
            for detail in row.get("reactant_details") or ():
                if not isinstance(detail, dict) or str(detail.get("role") or "").lower() not in REAGENT_ROLES:
                    continue
                molecule = canonical(detail.get("smiles") or "")
                if molecule is not None:
                    classified.add(molecule)
    return frozenset(classified | {canonical(value) or value for value in COMMON_REAGENTS})
