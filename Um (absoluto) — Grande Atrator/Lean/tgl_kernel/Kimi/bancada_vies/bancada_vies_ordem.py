#!/usr/bin/env python3
"""Bounded exact Taylor-order product-wave experiments for the E3 bias bench.

For a product point p and a Boolean assignment x, let c(x) be its exact number
of violated input clauses.  Order d uses the truncated polynomial

    T_d(beta,c) = sum_{j=0}^d (-beta)^j * binomial(c,j).

When d>=c this equals (1-beta)^c exactly.  The signed tilted mass of x is
Pr_p[x] * T_d(beta,c(x)).  If Z is the sum of all these masses, exact product
projection uses q_i = sum_{x_i=true} mass(x) / Z.  A zero Z raises
ZeroDenominatorError; no branch or acceptance decision is invented.

Only after that exact projection does this numerical test adapter clip each
coordinate to [0,1].  This clipping adapter is not a TM2 construction.  All
masses, projections, clipping decisions, F values, and acceptance decisions use
fractions.Fraction.  Assignment enumeration is explicitly exponential and
hard-capped; the default suite has at most six variables per case.

Order d=1 has the same constant and linear beta terms as the legacy bias map,
but exact division by Z generally adds higher-order terms.  Before clipping,

    q_i = legacy_i - beta^2*p_i*(1-p_i)*partial_i(F)*F/Z.

Thus exact order-1 equality with ``bancada_vies.bias_step`` is not asserted in
general.  ``order_one_comparison`` checks the stronger, precise statement: the
legacy map is exactly the linearization, with the displayed residual identity.

Scope: finite experiments only.  No polynomial-time procedure, general
convergence theorem, Lean proof, P=NP claim, or P!=NP claim is provided.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import bancada_vies as bench
import casos_vies as cases


DEFAULT_ORDERS = (1, 2, 3)
DEFAULT_BETAS = tuple(Fraction(text) for text in ("1/4", "1/2", "1"))
DEFAULT_MAX_STEPS = 6
DEFAULT_MAX_VARIABLES = 8


@dataclass(frozen=True)
class AssignmentEntry:
    """One enumerated assignment, represented by bits and exact clause cost."""

    mask: int
    cost: int


@dataclass(frozen=True)
class AssignmentTable:
    """A complete, bounded enumeration tied to one normalized CNF."""

    cnf: bench.CNF
    entries: tuple[AssignmentEntry, ...]
    max_variables: int

    @property
    def assignment_count(self) -> int:
        return len(self.entries)


@dataclass(frozen=True)
class WaveStep:
    """Exact projection output before and after the numerical clip adapter."""

    point: bench.Point
    unclipped_point: bench.Point
    total_mass: Fraction
    true_numerators: bench.Point
    clipped_coordinates: tuple[int, ...]
    clip_adjustments: bench.Point


class ZeroDenominatorError(ArithmeticError):
    """Fail closed when the exact signed tilted mass has Z=0."""

    def __init__(
        self,
        cnf: bench.CNF,
        point: bench.Point,
        beta: Fraction,
        order: int,
    ) -> None:
        self.n_vars = cnf.n_vars
        self.point = point
        self.beta = beta
        self.order = order
        super().__init__(
            f"zero tilted denominator at order={order}, beta={bench.fraction_text(beta)}"
        )

    def report(self, attempted_from_step: int) -> dict[str, Any]:
        return {
            "attempted_from_step": attempted_from_step,
            "order": self.order,
            "beta": bench.fraction_text(self.beta),
            "from_p": bench.point_text(self.point),
            "total_mass": "0",
            "handling": "fail closed: no new point, no F<1 acceptance, no branch selection",
        }


def validate_order(order: Any) -> int:
    if not isinstance(order, int) or isinstance(order, bool) or order < 0:
        raise ValueError("Taylor order must be a nonnegative integer")
    return order


def validate_cost(cost: Any) -> int:
    if not isinstance(cost, int) or isinstance(cost, bool) or cost < 0:
        raise ValueError("assignment cost must be a nonnegative integer")
    return cost


def taylor_weight(beta: Any, cost: int, order: int) -> Fraction:
    """Return T_order(beta,cost) exactly, using only integer binomials."""
    exact_beta = bench.as_fraction(beta)
    c = validate_cost(cost)
    d = validate_order(order)
    # Binomial(c,j)=0 for j>c; stopping there is the same finite polynomial.
    return sum(
        (
            Fraction((-exact_beta) ** j * math.comb(c, j))
            for j in range(min(d, c) + 1)
        ),
        Fraction(0),
    )


def assignment_cost(cnf: bench.CNF, mask: int) -> int:
    """Count violated normalized clauses at an integer bit-mask assignment."""
    violated = 0
    for clause in cnf.clauses:
        if clause.tautological:
            continue
        if not any(bool((mask >> i) & 1) == polarity for i, polarity in clause.literals):
            violated += 1
    return violated


def build_assignment_table(
    cnf: bench.CNF, max_variables: int = DEFAULT_MAX_VARIABLES
) -> AssignmentTable:
    """Enumerate all 2**n assignments, refusing anything above the hard cap."""
    if (
        not isinstance(max_variables, int)
        or isinstance(max_variables, bool)
        or max_variables < 0
    ):
        raise ValueError("max_variables must be a nonnegative integer")
    if cnf.n_vars > max_variables:
        raise ValueError(
            f"bounded product-wave enumeration refuses n={cnf.n_vars} > {max_variables}"
        )
    entries = tuple(
        AssignmentEntry(mask, assignment_cost(cnf, mask))
        for mask in range(1 << cnf.n_vars)
    )
    return AssignmentTable(cnf, entries, max_variables)


def product_probability(point: bench.Point, mask: int) -> Fraction:
    probability = Fraction(1)
    for i, coordinate in enumerate(point):
        probability *= coordinate if (mask >> i) & 1 else 1 - coordinate
    return probability


def product_wave_step(
    cnf: bench.CNF,
    values: Sequence[Any],
    beta: Any,
    order: int,
    *,
    table: Optional[AssignmentTable] = None,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> WaveStep:
    """Apply one exact signed product-wave projection, then clip as an adapter."""
    point = bench.validate_point(cnf, values)
    exact_beta = bench.as_fraction(beta)
    d = validate_order(order)
    if exact_beta < 0:
        raise ValueError("beta must be nonnegative")
    if table is None:
        table = build_assignment_table(cnf, max_variables=max_variables)
    elif table.cnf != cnf:
        raise ValueError("assignment table belongs to a different CNF")

    factors = {
        cost: taylor_weight(exact_beta, cost, d)
        for cost in sorted({entry.cost for entry in table.entries})
    }
    total_mass = Fraction(0)
    true_numerators = [Fraction(0) for _ in range(cnf.n_vars)]
    for entry in table.entries:
        base_probability = product_probability(point, entry.mask)
        if base_probability == 0 or factors[entry.cost] == 0:
            continue
        mass = base_probability * factors[entry.cost]
        total_mass += mass
        for i in range(cnf.n_vars):
            if (entry.mask >> i) & 1:
                true_numerators[i] += mass

    if total_mass == 0:
        raise ZeroDenominatorError(cnf, point, exact_beta, d)

    unclipped = tuple(numerator / total_mass for numerator in true_numerators)
    updated = tuple(
        min(Fraction(1), max(Fraction(0), coordinate)) for coordinate in unclipped
    )
    clipped_coordinates = tuple(
        i for i in range(cnf.n_vars) if updated[i] != unclipped[i]
    )
    adjustments = tuple(updated[i] - unclipped[i] for i in range(cnf.n_vars))
    return WaveStep(
        updated,
        unclipped,
        total_mass,
        tuple(true_numerators),
        clipped_coordinates,
        adjustments,
    )


def order_one_comparison(
    cnf: bench.CNF,
    values: Sequence[Any],
    beta: Any,
    *,
    table: Optional[AssignmentTable] = None,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> dict[str, Any]:
    """Check exact linear agreement and the higher-order legacy-map residual."""
    point = bench.validate_point(cnf, values)
    exact_beta = bench.as_fraction(beta)
    if exact_beta <= 0:
        raise ValueError("order-one comparison requires beta>0")
    wave = product_wave_step(
        cnf,
        point,
        exact_beta,
        1,
        table=table,
        max_variables=max_variables,
    )
    current_f = bench.evaluate(cnf, point)
    expected_z = 1 - exact_beta * current_f
    legacy_point, derivatives, displacements = bench.bias_step(
        cnf, point, exact_beta
    )
    legacy_unclipped = tuple(point[i] + displacements[i] for i in range(cnf.n_vars))
    actual_residual = tuple(
        wave.unclipped_point[i] - legacy_unclipped[i] for i in range(cnf.n_vars)
    )
    expected_residual = tuple(
        -exact_beta**2
        * point[i]
        * (1 - point[i])
        * derivatives[i]
        * current_f
        / wave.total_mass
        for i in range(cnf.n_vars)
    )
    errors = tuple(actual_residual[i] - expected_residual[i] for i in range(cnf.n_vars))
    linear_coefficients = tuple(
        -point[i] * (1 - point[i]) * derivatives[i] for i in range(cnf.n_vars)
    )
    linear_term_matches = (
        wave.total_mass == expected_z
        and all(error == 0 for error in errors)
        and all(
            displacements[i] == exact_beta * linear_coefficients[i]
            for i in range(cnf.n_vars)
        )
    )
    return {
        "beta": bench.fraction_text(exact_beta),
        "linear_term_matches_existing_map": linear_term_matches,
        "identity_passed": wave.total_mass == expected_z and all(
            error == 0 for error in errors
        ),
        "exact_unclipped_map_matches_legacy": wave.unclipped_point == legacy_unclipped,
        "exact_clipped_map_matches_legacy": wave.point == legacy_point,
        "F": bench.fraction_data(current_f),
        "Z": bench.fraction_data(wave.total_mass),
        "expected_Z": bench.fraction_data(expected_z),
        "wave_unclipped_p": bench.point_text(wave.unclipped_point),
        "legacy_unclipped_p": bench.point_text(legacy_unclipped),
        "wave_clipped_p": bench.point_text(wave.point),
        "legacy_clipped_p": bench.point_text(legacy_point),
        "linear_coefficients": bench.point_text(linear_coefficients),
        "actual_residual": bench.point_text(actual_residual),
        "expected_residual": bench.point_text(expected_residual),
        "identity_errors": bench.point_text(errors),
        "relation": (
            "wave_i=legacy_unclipped_i-beta^2*p_i*(1-p_i)*partial_i(F)*F/Z; "
            "therefore their beta Taylor coefficients agree through degree one"
        ),
    }


def _outcome(sat: bool, first_entry: Optional[int], stop_reason: str) -> str:
    if sat:
        if first_entry is not None:
            return "SAT_ENTERED_F_LT_1"
        if stop_reason == "MAP_STATIONARY":
            return "SAT_STATIONARY_FAILURE"
        if stop_reason == "ZERO_DENOMINATOR":
            return "SAT_ZERO_DENOMINATOR_FAILURE"
        return "SAT_STEP_LIMIT_FAILURE"
    if first_entry is not None:
        return "UNSAT_FALSE_ACCEPTANCE"
    if stop_reason == "ZERO_DENOMINATOR":
        return "UNSAT_ZERO_DENOMINATOR_LOWER_BOUND_HELD"
    if stop_reason == "MAP_STATIONARY":
        return "UNSAT_STATIONARY_LOWER_BOUND_HELD"
    return "UNSAT_LOWER_BOUND_HELD"


def run_dynamics(
    cnf: bench.CNF,
    order: int,
    beta: Any,
    max_steps: int,
    sat: bool,
    *,
    table: Optional[AssignmentTable] = None,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> dict[str, Any]:
    """Run one deterministic, exact, finite-horizon trajectory from uniform p."""
    d = validate_order(order)
    exact_beta = bench.as_fraction(beta)
    if exact_beta <= 0:
        raise ValueError("experiment beta values must be positive")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if table is None:
        table = build_assignment_table(cnf, max_variables=max_variables)

    initial = tuple(Fraction(1, 2) for _ in range(cnf.n_vars))
    point = initial
    current_f = bench.evaluate(cnf, point)
    steps = 0
    first_entry: Optional[int] = None
    first_f: Optional[Fraction] = None
    stop_reason: Optional[str] = None
    zero_denominator: Optional[dict[str, Any]] = None
    stationary: Optional[dict[str, Any]] = None
    first_nonuniform_step: Optional[int] = None
    clip_event_count = 0
    clipped_steps: list[int] = []
    trace: list[dict[str, Any]] = [
        {"step": 0, "F": bench.fraction_data(current_f), "p": bench.point_text(point)}
    ]

    minimum_f = current_f
    minimum_step = 0
    minimum_point = point

    while True:
        if current_f < 1:
            first_entry = steps
            first_f = current_f
            stop_reason = "F_LT_1" if sat else "FALSE_ACCEPTANCE_UNSAT_F_LT_1"
            break
        if steps >= max_steps:
            stop_reason = "STEP_LIMIT"
            break

        try:
            wave = product_wave_step(
                cnf, point, exact_beta, d, table=table, max_variables=max_variables
            )
        except ZeroDenominatorError as error:
            stop_reason = "ZERO_DENOMINATOR"
            zero_denominator = error.report(attempted_from_step=steps)
            break

        if wave.point == point:
            stop_reason = "MAP_STATIONARY"
            stationary = {
                "at_step": steps,
                "p": bench.point_text(point),
                "F": bench.fraction_data(current_f),
                "Z": bench.fraction_data(wave.total_mass),
                "unclipped_next_p": bench.point_text(wave.unclipped_point),
                "clipped_coordinates": list(wave.clipped_coordinates),
                "meaning": "the next clipped exact product-wave point equals the current point",
            }
            break

        point = wave.point
        steps += 1
        current_f = bench.evaluate(cnf, point)
        if wave.clipped_coordinates:
            clip_event_count += 1
            clipped_steps.append(steps)
        if first_nonuniform_step is None and point != initial:
            first_nonuniform_step = steps
        trace.append(
            {
                "step": steps,
                "F": bench.fraction_data(current_f),
                "p": bench.point_text(point),
                "Z": bench.fraction_data(wave.total_mass),
                "unclipped_p": bench.point_text(wave.unclipped_point),
                "clipped_coordinates": list(wave.clipped_coordinates),
                "clip_adjustments": bench.point_text(wave.clip_adjustments),
            }
        )
        if current_f < minimum_f:
            minimum_f = current_f
            minimum_step = steps
            minimum_point = point

    assert stop_reason is not None
    false_acceptance = not sat and first_entry is not None
    return {
        "order": d,
        "beta": bench.fraction_text(exact_beta),
        "initial_p": bench.point_text(initial),
        "initial_F": bench.fraction_data(bench.evaluate(cnf, initial)),
        "steps_executed": steps,
        "step_limit": max_steps,
        "stop_reason": stop_reason,
        "outcome": _outcome(sat, first_entry, stop_reason),
        "first_step_F_lt_1": first_entry,
        "first_F_lt_1": bench.fraction_data(first_f) if first_f is not None else None,
        "min_F": bench.fraction_data(minimum_f),
        "min_step": minimum_step,
        "min_p": bench.point_text(minimum_point),
        "final_F": bench.fraction_data(current_f),
        "final_p": bench.point_text(point),
        "zero_denominator": zero_denominator,
        "stationary": stationary,
        "escaped_uniform": first_nonuniform_step is not None,
        "first_nonuniform_step": first_nonuniform_step,
        "clip_event_count": clip_event_count,
        "clipped_steps": clipped_steps,
        "F_trace": trace,
        "false_acceptance": false_acceptance,
        "acceptance_rule": "exact Fraction F<1 only; zero denominator never accepts",
        "horizon_note": "STEP_LIMIT is only a finite-horizon miss, not nonconvergence",
    }


def experiment_cases() -> list[dict[str, Any]]:
    """Build only the requested small cases; PHP(5,4) is deliberately excluded."""
    documents: list[dict[str, Any]] = [
        {
            "name": "formulaDaMedia",
            "family": "PR47",
            "n_vars": 5,
            "clauses": cases.formula_da_media(),
            "expected_sat": True,
            "expected_name_count": 8,
            "expected_names": cases.FORMULA_DA_MEDIA_NAMES,
        }
    ]
    for n in (2, 3):
        documents.append(
            {
                "name": f"UniqueEvenParity_n{n}",
                "family": "AnchoredUniqueParity",
                "n_vars": n,
                "clauses": cases.unique_even_parity(n),
                "expected_sat": True,
                "expected_name_count": 1,
                "expected_names": ["0" * n],
            }
        )
    for blocks in (2, 3):
        documents.append(
            {
                "name": f"IndependentEvenParity_{blocks}blocks",
                "family": "IndependentEvenParityBlocks",
                "n_vars": 2 * blocks,
                "clauses": cases.independent_even_parities(blocks),
                "expected_sat": True,
                "expected_name_count": 1 << blocks,
            }
        )
    documents.append(
        {
            "name": "PHP_3_2",
            "family": "Pigeonhole UNSAT",
            "n_vars": 6,
            "clauses": cases.php(3, 2),
            "expected_sat": False,
            "expected_name_count": 0,
            "expected_names": [],
        }
    )
    return documents


def run_grid(
    case_documents: Sequence[dict[str, Any]],
    orders: Sequence[int] = DEFAULT_ORDERS,
    betas: Sequence[Any] = DEFAULT_BETAS,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_variables: int = DEFAULT_MAX_VARIABLES,
) -> dict[str, Any]:
    """Run the deterministic order/beta grid with independent SAT enumeration."""
    exact_orders = tuple(validate_order(order) for order in orders)
    exact_betas = tuple(bench.as_fraction(beta) for beta in betas)
    if not exact_orders or any(order <= 0 for order in exact_orders):
        raise ValueError("experiment orders must be nonempty and positive")
    if not exact_betas or any(beta <= 0 for beta in exact_betas):
        raise ValueError("experiment betas must be nonempty and positive")

    case_reports: list[dict[str, Any]] = []
    flat: list[tuple[dict[str, Any], dict[str, Any]]] = []
    order_one_checks: list[dict[str, Any]] = []
    for raw_case in case_documents:
        cnf = bench.CNF.from_raw(raw_case["clauses"], raw_case.get("n_vars"))
        table = build_assignment_table(cnf, max_variables=max_variables)
        names, tested = bench.enumerate_names(cnf, max_variables=max_variables)
        sat = bool(names)
        if "expected_sat" in raw_case and sat != raw_case["expected_sat"]:
            raise AssertionError(f"SAT metadata mismatch in {raw_case['name']}")
        if "expected_name_count" in raw_case and len(names) != raw_case["expected_name_count"]:
            raise AssertionError(f"Name-count mismatch in {raw_case['name']}")
        if "expected_names" in raw_case and set(names) != set(raw_case["expected_names"]):
            raise AssertionError(f"Name-set mismatch in {raw_case['name']}")

        uniform = tuple(Fraction(1, 2) for _ in range(cnf.n_vars))
        comparison = order_one_comparison(
            cnf, uniform, Fraction(1, 4), table=table, max_variables=max_variables
        )
        comparison["case"] = raw_case["name"]
        order_one_checks.append(comparison)
        if not comparison["linear_term_matches_existing_map"]:
            raise AssertionError(f"order-one linearization check failed in {raw_case['name']}")

        report: dict[str, Any] = {
            "name": raw_case["name"],
            "family": raw_case.get("family", "unspecified"),
            "n_vars": cnf.n_vars,
            "raw_clause_count": len(raw_case["clauses"]),
            "normalized_clauses": cnf.to_json(),
            "sat": sat,
            "name_count": len(names),
            "names": names,
            "sat_oracle": {
                "method": "independent exhaustive Boolean bit-mask enumeration",
                "assignments_tested": tested,
                "assignment_space_size": 1 << cnf.n_vars,
                "max_variables": max_variables,
            },
            "wave_assignment_count": table.assignment_count,
            "uniform_F": bench.fraction_data(bench.evaluate(cnf, uniform)),
            "runs": [],
        }
        for order in exact_orders:
            for beta in exact_betas:
                run = run_dynamics(
                    cnf,
                    order,
                    beta,
                    max_steps=max_steps,
                    sat=sat,
                    table=table,
                    max_variables=max_variables,
                )
                report["runs"].append(run)
                flat.append((report, run))
        case_reports.append(report)

    sat_runs = [(case, run) for case, run in flat if case["sat"]]
    unsat_runs = [(case, run) for case, run in flat if not case["sat"]]
    sat_entered = [(case, run) for case, run in sat_runs if run["first_step_F_lt_1"] is not None]
    false_acceptances = [
        (case, run) for case, run in unsat_runs if run["first_step_F_lt_1"] is not None
    ]
    parity_runs = [
        (case, run)
        for case, run in flat
        if case["family"] == "IndependentEvenParityBlocks"
    ]

    by_order_beta: list[dict[str, Any]] = []
    for order in exact_orders:
        for beta in exact_betas:
            group = [
                (case, run)
                for case, run in flat
                if run["order"] == order and Fraction(run["beta"]) == beta
            ]
            outcomes = Counter(run["outcome"] for _, run in group)
            stops = Counter(run["stop_reason"] for _, run in group)
            group_parity = [
                run for case, run in group if case["family"] == "IndependentEvenParityBlocks"
            ]
            by_order_beta.append(
                {
                    "order": order,
                    "beta": bench.fraction_text(beta),
                    "run_count": len(group),
                    "outcomes": dict(sorted(outcomes.items())),
                    "stop_reasons": dict(sorted(stops.items())),
                    "sat_entered_F_lt_1_count": sum(
                        case["sat"] and run["first_step_F_lt_1"] is not None
                        for case, run in group
                    ),
                    "unsat_false_acceptance_count": sum(
                        not case["sat"] and run["first_step_F_lt_1"] is not None
                        for case, run in group
                    ),
                    "parity_uniform_escape_count": sum(
                        run["escaped_uniform"] for run in group_parity
                    ),
                }
            )

    parity_by_order = []
    for order in exact_orders:
        group = [run for _, run in parity_runs if run["order"] == order]
        parity_by_order.append(
            {
                "order": order,
                "run_count": len(group),
                "escaped_uniform_count": sum(run["escaped_uniform"] for run in group),
                "stationary_at_uniform_count": sum(
                    run["stop_reason"] == "MAP_STATIONARY" and not run["escaped_uniform"]
                    for run in group
                ),
                "zero_denominator_at_uniform_count": sum(
                    run["stop_reason"] == "ZERO_DENOMINATOR" and not run["escaped_uniform"]
                    for run in group
                ),
                "escaped_known_stationary_wall": any(
                    run["escaped_uniform"] for run in group
                ),
            }
        )

    summary = {
        "case_count": len(case_reports),
        "run_count": len(flat),
        "sat_case_count": sum(case["sat"] for case in case_reports),
        "unsat_case_count": sum(not case["sat"] for case in case_reports),
        "sat_runs_entered_F_lt_1": len(sat_entered),
        "sat_runs_never_entered_F_lt_1": len(sat_runs) - len(sat_entered),
        "sat_stationary_failure_count": sum(
            run["stop_reason"] == "MAP_STATIONARY" for _, run in sat_runs
        ),
        "sat_zero_denominator_failure_count": sum(
            run["stop_reason"] == "ZERO_DENOMINATOR" for _, run in sat_runs
        ),
        "sat_step_limit_failure_count": sum(
            run["stop_reason"] == "STEP_LIMIT" for _, run in sat_runs
        ),
        "unsat_runs_with_F_lt_1_false_acceptance": len(false_acceptances),
        "unsat_runs_respecting_F_gte_1": len(unsat_runs) - len(false_acceptances),
        "zero_denominator_run_count": sum(
            run["stop_reason"] == "ZERO_DENOMINATOR" for _, run in flat
        ),
        "map_stationary_run_count": sum(
            run["stop_reason"] == "MAP_STATIONARY" for _, run in flat
        ),
        "step_limit_run_count": sum(
            run["stop_reason"] == "STEP_LIMIT" for _, run in flat
        ),
        "runs_with_clipping": sum(run["clip_event_count"] > 0 for _, run in flat),
        "order_one_linear_check_count": len(order_one_checks),
        "order_one_linear_check_failures": sum(
            not check["linear_term_matches_existing_map"] for check in order_one_checks
        ),
        "order_one_exact_clipped_legacy_matches": sum(
            check["exact_clipped_map_matches_legacy"] for check in order_one_checks
        ),
        "parity_uniform_escape_count": sum(
            run["escaped_uniform"] for _, run in parity_runs
        ),
    }

    return {
        "schema_version": 1,
        "model": {
            "cost": "c(x)=number of violated normalized input clauses; F(p)=sum_x Pr_p[x]*c(x)",
            "taylor": "T_d(beta,c)=sum_{j=0}^d (-beta)^j*binomial(c,j); exact for d>=c",
            "tilt": "mass(x)=Pr_p[x]*T_d(beta,c(x)); signed masses are retained exactly",
            "projection": "q_i=sum_{x_i=true} mass(x)/Z, Z=sum_x mass(x), all Fraction",
            "zero_denominator": "Z=0 fails closed with no new point and no acceptance",
            "clip_adapter": (
                "clip q_i to [0,1] only after exact projection; this numerical test "
                "adapter is not a TM2 construction"
            ),
            "start": "p_i=1/2 for every variable",
            "F_trace": "exact F at the start and after every successful step",
            "order_one_legacy_relation": (
                "same constant and linear beta terms as bias_step; exact residual before "
                "clipping is -beta^2*p_i*(1-p_i)*partial_i(F)*F/Z"
            ),
        },
        "scope": {
            "orders": list(exact_orders),
            "betas": [bench.fraction_text(beta) for beta in exact_betas],
            "max_steps_per_run": max_steps,
            "max_variables": max_variables,
            "maximum_assignments_enumerated_per_case": 1 << max_variables,
            "actual_maximum_case_variables": max(
                (case["n_vars"] for case in case_reports), default=0
            ),
            "excluded_cases": [
                {"name": "PHP_5_4", "reason": "outside this small bounded order suite"}
            ],
            "limitations": [
                "Bounded exponential enumeration only; no polynomial-runtime claim.",
                "No P=NP or P!=NP claim and no Lean proof.",
                "No general convergence claim; STEP_LIMIT is a finite-horizon miss only.",
                "Clipping after signed projection is a numerical test adapter, not TM2.",
            ],
        },
        "summary": summary,
        "by_order_beta": by_order_beta,
        "parity_wall_by_order": parity_by_order,
        "order_one_validation": order_one_checks,
        "cases": case_reports,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--output", type=Path, default=base / "resultado_vies_ordem.json")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--max-variables", type=int, default=DEFAULT_MAX_VARIABLES)
    parser.add_argument(
        "--orders", default=",".join(str(order) for order in DEFAULT_ORDERS)
    )
    parser.add_argument(
        "--betas",
        default=",".join(bench.fraction_text(beta) for beta in DEFAULT_BETAS),
    )
    args = parser.parse_args(argv)

    try:
        orders = [int(text.strip()) for text in args.orders.split(",") if text.strip()]
        betas = [bench.as_fraction(text.strip()) for text in args.betas.split(",") if text.strip()]
        result = run_grid(
            experiment_cases(),
            orders=orders,
            betas=betas,
            max_steps=args.max_steps,
            max_variables=args.max_variables,
        )
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception as error:
        print(f"ORDER_BENCH_INTERNAL_ERROR: {type(error).__name__}: {error}")
        print("EXIT_CODE=2")
        return 2

    print("E3 exact Taylor-order product-wave bench")
    print(
        f"cases={len(result['cases'])} runs={result['summary']['run_count']} "
        f"max_steps={args.max_steps} max_variables={args.max_variables}"
    )
    print("Exact Fraction masses/projection/F; clip only after projection (adapter, not TM2).")
    for check in result["order_one_validation"]:
        print(
            f"ORDER_ONE case={check['case']} beta={check['beta']} "
            f"linear_match={check['linear_term_matches_existing_map']} "
            f"exact_clipped_legacy_match={check['exact_clipped_map_matches_legacy']} "
            f"residual={check['actual_residual']}"
        )
    for case in result["cases"]:
        print(
            f"CASE {case['name']}: n={case['n_vars']} SAT={case['sat']} "
            f"Names={case['name_count']} initial_F={case['uniform_F']['fraction']}"
        )
        for run in case["runs"]:
            first_value = (
                run["first_F_lt_1"]["fraction"]
                if run["first_F_lt_1"] is not None
                else "None"
            )
            print(
                f"  d={run['order']} beta={run['beta']} outcome={run['outcome']} "
                f"stop={run['stop_reason']} steps={run['steps_executed']} "
                f"first_step={run['first_step_F_lt_1']} first_F={first_value} "
                f"final_F={run['final_F']['fraction']} "
                f"escaped_uniform={run['escaped_uniform']} clips={run['clip_event_count']}"
            )
    print("SUMMARY " + json.dumps(result["summary"], sort_keys=True))
    for row in result["parity_wall_by_order"]:
        print("PARITY_WALL " + json.dumps(row, sort_keys=True))
    print(f"WROTE {args.output}")

    summary = result["summary"]
    if summary["unsat_runs_with_F_lt_1_false_acceptance"]:
        print("EXIT_CODE=2 (UNSAT false acceptance is an implementation falsifier)")
        return 2
    if summary["sat_runs_never_entered_F_lt_1"]:
        print("EXIT_CODE=1 (bounded SAT failure/stationarity/zero-denominator results present)")
        return 1
    print("EXIT_CODE=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
