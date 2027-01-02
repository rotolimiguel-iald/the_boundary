#!/usr/bin/env python3
"""Deterministic case builders for the E3 bias-dynamics bench.

A literal is ``[variable, polarity]``: polarity ``true`` is positive and
``false`` is negative.  A Name means a satisfying Boolean assignment.

The unique-parity cases contain one full even-parity CNF plus n-1 negative
unit anchors.  A lone parity equation on n>1 variables has 2**(n-1) Names, so
it would be incorrect to call it unique; the anchors leave exactly 000...0.

This module only constructs finite inputs.  Satisfiability and uniqueness are
independently checked by bounded enumeration in ``bancada_vies.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RawClause = list[list[Any]]
RawCNF = list[RawClause]


def formula_da_media() -> RawCNF:
    """The seven clauses of PR47's formulaDaMedia, without rearrangement."""
    return [
        [[0, True], [3, True]],
        [[2, False], [3, True]],
        [[1, True], [2, True], [3, False], [4, True]],
        [[0, False], [1, False], [3, False], [4, True]],
        [[3, True], [4, False]],
        [[0, True], [4, False]],
        [[2, False], [4, False]],
    ]


FORMULA_DA_MEDIA_NAMES = [
    "10000",
    "11000",
    "01010",
    "00110",
    "10110",
    "01110",
    "10011",
    "11011",
]


def even_parity_clauses(n: int, offset: int = 0) -> RawCNF:
    """CNF for even parity, with one clause per forbidden odd assignment.

    To forbid assignment a, the clause contains the negation of every bit of
    a.  Thus that clause fails at a and at no other vertex of the same block.
    """
    if n <= 0:
        raise ValueError("parity blocks must have positive size")
    clauses: RawCNF = []
    for mask in range(1 << n):
        bits = [bool((mask >> i) & 1) for i in range(n)]
        if sum(bits) % 2 == 1:
            clauses.append(
                [[offset + i, not bits[i]] for i in range(n)]
            )
    return clauses


def unique_even_parity(n: int) -> RawCNF:
    """Even parity on n variables, anchored to exactly one Name.

    The first n-1 variables are fixed to false by negative unit clauses.  The
    parity equation then forces the final variable to false as well.
    """
    if n < 2:
        raise ValueError("the requested unique-parity family starts at n=2")
    return even_parity_clauses(n) + [[[i, False]] for i in range(n - 1)]


def php(pigeons: int, holes: int) -> RawCNF:
    """Standard PHP(pigeons,holes), with variable pigeon*holes+hole.

    Every pigeon has at least one hole.  For each hole, every pair of pigeons
    is forbidden to occupy that hole simultaneously.  These are respectively
    the positive long clauses and the negative binary clauses.  No additional
    functional-at-most-one clauses are needed for the pigeonhole contradiction.
    """
    if pigeons <= 0 or holes <= 0:
        raise ValueError("PHP dimensions must be positive")

    def variable(pigeon: int, hole: int) -> int:
        return pigeon * holes + hole

    clauses: RawCNF = []
    for pigeon in range(pigeons):
        clauses.append(
            [[variable(pigeon, hole), True] for hole in range(holes)]
        )
    for hole in range(holes):
        for first in range(pigeons):
            for second in range(first + 1, pigeons):
                clauses.append(
                    [
                        [variable(first, hole), False],
                        [variable(second, hole), False],
                    ]
                )
    return clauses


def independent_even_parities(blocks: int) -> RawCNF:
    """Disjoint two-variable even parities; uniform p is an exact fixed point.

    Each block contributes two clauses of failure 1/4 at p=1/2 and has zero
    uniform partial derivatives.  The whole formula is SAT with 2**blocks
    Names, while its uniform expected cost is blocks/2.  In particular, two or
    more blocks give SAT instances that never enter F<1 under the specified
    bias map from this start.  This is a stationarity witness, not a claim that
    the point is a local minimum.
    """
    if blocks < 2:
        raise ValueError("use at least two blocks for a nontrivial F>=1 witness")
    clauses: RawCNF = []
    for block in range(blocks):
        clauses.extend(even_parity_clauses(2, offset=2 * block))
    return clauses


def build_cases() -> list[dict[str, Any]]:
    """Return the bounded suite in deterministic execution order."""
    cases: list[dict[str, Any]] = [
        {
            "name": "formulaDaMedia",
            "family": "PR47",
            "n_vars": 5,
            "clauses": formula_da_media(),
            "expected_sat": True,
            "expected_name_count": 8,
            "expected_names": FORMULA_DA_MEDIA_NAMES,
            "description": "Exact PR47 formulaDaMedia: 5 variables, 7 clauses, 8 Names.",
        }
    ]
    for n in (2, 3, 4):
        cases.append(
            {
                "name": f"UniqueEvenParity_n{n}",
                "family": "AnchoredUniqueParity",
                "n_vars": n,
                "clauses": unique_even_parity(n),
                "expected_sat": True,
                "expected_name_count": 1,
                "expected_names": ["0" * n],
                "description": (
                    "One even-parity equation plus n-1 false unit anchors; "
                    "bounded enumeration must certify the unique Name."
                ),
            }
        )
    for pigeons, holes in ((3, 2), (5, 4)):
        cases.append(
            {
                "name": f"PHP_{pigeons}_{holes}",
                "family": "Pigeonhole UNSAT",
                "n_vars": pigeons * holes,
                "clauses": php(pigeons, holes),
                "expected_sat": False,
                "expected_name_count": 0,
                "expected_names": [],
                "description": (
                    "Standard pigeonhole CNF.  UNSAT implies F(p)>=1 for every "
                    "probability vector, so every exact F<1 is a false acceptance."
                ),
            }
        )
    for blocks in (2, 3):
        cases.append(
            {
                "name": f"IndependentEvenParity_{blocks}blocks",
                "family": "IndependentEvenParityBlocks",
                "n_vars": 2 * blocks,
                "clauses": independent_even_parities(blocks),
                "expected_sat": True,
                "expected_name_count": 1 << blocks,
                "description": (
                    "Disjoint even parities; exact uniform fixed point and "
                    "deliberate visible SAT failure for every positive beta."
                ),
            }
        )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("casos_vies.json"),
        help="JSON destination (default: alongside this module)",
    )
    args = parser.parse_args()
    document = {
        "schema_version": 1,
        "literal_convention": "[zero_based_variable, polarity], true=positive",
        "name_convention": "A Name is a satisfying Boolean assignment.",
        "cases": build_cases(),
    }
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(document['cases'])} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
