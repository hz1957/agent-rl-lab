#!/usr/bin/env python3
"""Build the full-corpus precedents artifact beside a release, for ``corpus="all"`` runs.

    uv run python -m dataset.build_precedents --release data/release/RetroEnv-RL

writes ``<release>/serving/precedents-all.sqlite``. ``serving.sqlite`` stores train-visible
precedents only, so without this artifact every ``--corpus all`` process fingerprints the
whole reaction corpus at startup (about 15-20 minutes for the 343,665-reaction release).
With it, the process reads the stored rows instead.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from retroenv.serving import ALL_PRECEDENTS_FILE, build_all_precedents

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASE = ROOT / "data" / "release" / "RetroEnv-RL"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE, help="release directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="artifact directory (default: <release>/serving)",
    )
    args = parser.parse_args()
    output = args.output if args.output is not None else args.release / "serving"
    described = build_all_precedents(args.release, output)
    print(json.dumps(described, indent=2))
    print(f"wrote {output / ALL_PRECEDENTS_FILE}")


if __name__ == "__main__":
    main()
