#!/usr/bin/env python3
"""Rigorous finite bench for first-order E3 bias dynamics on CNF formulas.

For independent Boolean variables with P[X_i=true] = p_i, a positive literal
x_i fails with probability 1-p_i and a negative literal not-x_i fails with
probability p_i.  If C_j is the failure event of clause j, then

    F(p) = sum_j product_{literals i in j} Pr[literal i fails].

Normalization is semantic, not merely syntactic: repeated literals in a clause
are collapsed; a clause containing both polarities of one variable is a
tautology and has identically zero failure and derivative; an empty clause has
failure 1.  Identical clauses are *not* merged, because F is a sum over the
input clause list and therefore preserves their multiplicity.

The exact partial derivative omits one occurrence of the differentiated
variable from each normalized clause product.  Its sign is -1 for a positive
literal and +1 for a negative literal.  Every run cross-checks this expression
against exact evaluation difference quotients.  Since F is affine in each
coordinate after normalization, for nonzero h this is an exact identity:

    partial_i F(p) = (F(p + h e_i) - F(p)) / h.

The implemented simultaneous first-order projected betatgl step is

    q_i = p_i - beta * p_i * (1-p_i) * partial_i F(p)
    p'_i = min(1, max(0, q_i)).

Clipping is the projection onto [0,1]; all coordinates use the old p and old
gradient.  Exact Fraction comparisons, not floating-point tolerances, decide
F<1, clipping, minima, and stationarity.  Decimal numbers in output are display
approximations only.

Two stationarity notions are reported separately.  ``map_stationary`` means
one additional *bias* step leaves p unchanged.  ``kkt_stationary`` is the usual
projected-gradient condition for minimizing F over the box: partial_i>=0 at
p_i=0, partial_i<=0 at p_i=1, and partial_i=0 at an interior coordinate.  The
bias factor p_i(1-p_i) can make a boundary point map-stationary even when the
KKT condition fails; neither notion is silently substituted for the other.

For an UNSAT CNF, every Boolean assignment violates at least one clause, so
its expected violated-clause count obeys F(p)>=1 for every p in [0,1]^n.  Thus
an exact F<1 on PHP is an implementation falsifier, never a near-SAT acceptance.

Scope: this is a bounded numerical/exact experiment with an explicitly
exponential 2**n Boolean enumeration oracle (capped by max_variables).  It does
not compute a polynomial-time tape procedure, prove a Lean theorem, establish
general convergence, or imply P=NP or P!=NP.  A non-stationary SAT run that
reaches the step limit is only a failure within that finite horizon.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Optional, Sequence


if hasattr(sys, "set_int_max_str_digits"):
    # Exact late-trace integers may exceed Python's defensive default digit
    # limit.  No decimal approximation is used to make a dynamics decision.
    sys.set_int_max_str_digits(0)

Literal = tuple[int, bool]
Point = tuple[Fraction, ...]
DEFAULT_BETAS = tuple(Fraction(text) for text in ("1/64", "1/16", "1/4", "1/2", "1"))


@dataclass(frozen=True)
class Clause:
    """A normalized clause; a tautology stores no literals and has zero cost."""

    literals: tuple[Literal, ...]
    tautological: bool = False

    def to_json(self) -> Any:
        if self.tautological:
            return "TAUTOLOGY"
        return [[index, polarity] for index, polarity in self.literals]


@dataclass(frozen=True)
class CNF:
    """A finite normalized CNF with an explicit variable count."""

    n_vars: int
    clauses: tuple[Clause, ...]

    @classmethod
    def from_raw(cls, raw: Any, n_vars: Optional[int] = None) -> "CNF":
        if not isinstance(raw, (list, tuple)):
            raise ValueError("CNF must be a list of clauses")
        if n_vars is not None and (
            not isinstance(n_vars, int) or isinstance(n_vars, bool) or n_vars < 0
        ):
            raise ValueError("n_vars must be a nonnegative integer")

        inferred = -1
        parsed: list[list[Literal]] = []
        for clause_number, raw_clause in enumerate(raw):
            if not isinstance(raw_clause, (list, tuple)):
                raise ValueError(f"clause {clause_number} must be a list")
            clause: list[Literal] = []
            for literal_number, literal in enumerate(raw_clause):
                if not isinstance(literal, (list, tuple)) or len(literal) != 2:
                    raise ValueError(
                        f"literal {clause_number}/{literal_number} must be [index, polarity]"
                    )
                index, polarity = literal
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or index < 0
                ):
                    raise ValueError(f"invalid variable index at {clause_number}/{literal_number}")
                if not isinstance(polarity, bool):
                    raise ValueError(f"invalid polarity at {clause_number}/{literal_number}")
                inferred = max(inferred, index)
                clause.append((index, polarity))
            parsed.append(clause)

        size = inferred + 1 if n_vars is None else n_vars
        if inferred >= size:
            raise ValueError("a literal index exceeds the declared n_vars")

        normalized: list[Clause] = []
        for clause in parsed:
            by_variable: dict[int, bool] = {}
            tautological = False
            for index, polarity in clause:
                previous = by_variable.get(index)
                if previous is None:
                    by_variable[index] = polarity
                elif previous != polarity:
                    tautological = True
                    break
                # An identical repeated literal is deliberately ignored.
            if tautological:
                normalized.append(Clause((), tautological=True))
            else:
                normalized.append(
                    Clause(tuple(sorted(by_variable.items())), tautological=False)
                )
        return cls(size, tuple(normalized))

    def to_json(self) -> list[Any]:
        return [clause.to_json() for clause in self.clauses]


def as_fraction(value: Any) -> Fraction:
    """Accept exact JSON-friendly rational inputs; reject binary floats."""
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError("Boolean and float values are not exact rational inputs")
    if isinstance(value, (Fraction, int, str)):
        return Fraction(value)
    raise ValueError(f"unsupported exact rational input: {value!r}")


def validate_point(cnf: CNF, values: Sequence[Any]) -> Point:
    if len(values) != cnf.n_vars:
        raise ValueError("probability vector has the wrong dimension")
    point = tuple(as_fraction(value) for value in values)
    if any(value < 0 or value > 1 for value in point):
        raise ValueError("probability coordinates must lie in [0,1]")
    return point


def literal_failure(polarity: bool, probability: Fraction) -> Fraction:
    return 1 - probability if polarity else probability


def clause_failure(clause: Clause, point: Point) -> Fraction:
    if clause.tautological:
        return Fraction(0)
    product = Fraction(1)  # The empty clause always fails.
    for index, polarity in clause.literals:
        product *= literal_failure(polarity, point[index])
    return product


def evaluate(cnf: CNF, values: Sequence[Any]) -> Fraction:
    """Evaluate the expected violated-clause count exactly."""
    point = validate_point(cnf, values)
    return sum((clause_failure(clause, point) for clause in cnf.clauses), Fraction(0))


def partial_unchecked(cnf: CNF, point: Point, variable: int) -> Fraction:
    """Exact signed omitted-product derivative, with an already validated point."""
    total = Fraction(0)
    for clause in cnf.clauses:
        if clause.tautological:
            continue
        for index, polarity in clause.literals:
            if index != variable:
                continue
            product = Fraction(1)
            for other_index, other_polarity in clause.literals:
                if other_index != variable:
                    product *= literal_failure(other_polarity, point[other_index])
            total += product if not polarity else -product
            # Normalization guarantees at most one literal for this variable.
            break
    return total


def partial(cnf: CNF, values: Sequence[Any], variable: int) -> Fraction:
    point = validate_point(cnf, values)
    if not 0 <= variable < cnf.n_vars:
        raise IndexError("derivative variable is out of range")
    return partial_unchecked(cnf, point, variable)


def gradient(cnf: CNF, values: Sequence[Any]) -> Point:
    point = validate_point(cnf, values)
    return tuple(partial_unchecked(cnf, point, i) for i in range(cnf.n_vars))


def gradient_evaluation_check(
    cnf: CNF, values: Sequence[Any], expected: Optional[Sequence[Fraction]] = None
) -> dict[str, Any]:
    """Cross-check every coordinate with an exact in-box difference quotient.

    The chosen h is +/-1/7, directed inward whenever necessary.  Because each
    coordinate occurs at most once per normalized clause, no finite-difference
    approximation or second-order remainder is involved.
    """
    point = validate_point(cnf, values)
    actual = gradient(cnf, point) if expected is None else tuple(expected)
    if len(actual) != cnf.n_vars:
        raise ValueError("expected gradient has the wrong dimension")
    errors: list[Fraction] = []
    increments: list[Fraction] = []
    for i in range(cnf.n_vars):
        h = Fraction(1, 7) if point[i] <= Fraction(6, 7) else Fraction(-1, 7)
        shifted = list(point)
        shifted[i] += h
        quotient = (evaluate(cnf, shifted) - evaluate(cnf, point)) / h
        errors.append(abs(quotient - actual[i]))
        increments.append(h)
    maximum = max(errors, default=Fraction(0))
    return {
        "passed": maximum == 0,
        "coordinate_count": cnf.n_vars,
        "max_abs_error": fraction_data(maximum),
        "errors": [fraction_text(error) for error in errors],
        "increments": [fraction_text(h) for h in increments],
        "method": "exact one-coordinate difference quotient; F is coordinate-affine",
    }


def bias_step(cnf: CNF, values: Sequence[Any], beta: Any) -> tuple[Point, Point, Point]:
    """Return (new point, old gradient, unprojected displacement).

    Projection is exact coordinate-wise clipping after the simultaneous update.
    """
    point = validate_point(cnf, values)
    exact_beta = as_fraction(beta)
    if exact_beta < 0:
        raise ValueError("beta must be nonnegative")
    derivatives = gradient(cnf, point)
    displacements = tuple(
        -exact_beta * point[i] * (1 - point[i]) * derivatives[i]
        for i in range(cnf.n_vars)
    )
    updated = tuple(
        min(Fraction(1), max(Fraction(0), point[i] + displacements[i]))
        for i in range(cnf.n_vars)
    )
    return updated, derivatives, displacements


def kkt_violations(point: Point, derivatives: Point) -> Point:
    """Exact projected-gradient/KKT residual for minimization over [0,1]^n."""
    violations: list[Fraction] = []
    for probability, derivative in zip(point, derivatives):
        if probability == 0:
            violations.append(max(Fraction(0), -derivative))
        elif probability == 1:
            violations.append(max(Fraction(0), derivative))
        else:
            violations.append(abs(derivative))
    return tuple(violations)


def fraction_text(value: Fraction) -> str:
    """Lossless rational representation used by every exact JSON number."""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def fraction_data(value: Fraction) -> dict[str, str]:
    """Store an exact fraction and a clearly labelled display approximation."""
    value = Fraction(value)
    with localcontext() as context:
        context.prec = 18
        approximation = Decimal(value.numerator) / Decimal(value.denominator)
        approx_text = format(approximation, ".16g")
    return {
        "fraction": fraction_text(value),
        "approx_decimal": approx_text,
    }


def point_text(point: Sequence[Fraction]) -> list[str]:
    return [fraction_text(value) for value in point]


def max_abs(values: Iterable[Fraction]) -> Fraction:
    return max((abs(value) for value in values), default=Fraction(0))


def enumerate_names(
    cnf: CNF, max_variables: int = 20
) -> tuple[list[str], int]:
    """Independently enumerate all 2**n Boolean assignments, up to a hard cap.

    Integer bit masks make this independent of the continuous F evaluator.
    Clause order is changed only to reject unsatisfying assignments earlier.
    The returned bit strings use variable order 0,1,...,n-1.
    """
    if cnf.n_vars > max_variables:
        raise ValueError(
            f"bounded enumeration refuses n={cnf.n_vars} > {max_variables}"
        )
    masks: list[tuple[int, int]] = []
    for clause in cnf.clauses:
        if clause.tautological:
            continue
        positive = 0
        negative = 0
        for index, polarity in clause.literals:
            if polarity:
                positive |= 1 << index
            else:
                negative |= 1 << index
        # Failure iff no positive bit is true and every negative bit is true.
        masks.append((positive, negative))
    masks.sort(key=lambda pair: (pair[0] | pair[1]).bit_count())

    names: list[str] = []
    tested = 0
    for bits in range(1 << cnf.n_vars):
        tested += 1
        for positive, negative in masks:
            if bits & positive == 0 and bits & negative == negative:
                break
        else:
            names.append(
                "".join("1" if (bits >> i) & 1 else "0" for i in range(cnf.n_vars))
            )
    return names, tested


def assignment_weighted_cost(cnf: CNF, values: Sequence[Any]) -> Fraction:
    """Independent finite identity: sum_x Pr_p[x] * (# violated clauses at x).

    This helper is intended for small test instances, not for the main grid.
    """
    point = validate_point(cnf, values)
    if cnf.n_vars > 20:
        raise ValueError("assignment-weighted evaluation is bounded to n<=20")
    total = Fraction(0)
    for bits in range(1 << cnf.n_vars):
        probability = Fraction(1)
        assignment = []
        for i in range(cnf.n_vars):
            bit = bool((bits >> i) & 1)
            assignment.append(bit)
            probability *= point[i] if bit else 1 - point[i]
        violated = 0
        for clause in cnf.clauses:
            if clause.tautological:
                continue
            if not any(assignment[i] == polarity for i, polarity in clause.literals):
                violated += 1
        total += probability * violated
    return total


def stationarity_report(cnf: CNF, point: Point, beta: Fraction) -> dict[str, Any]:
    derivatives = gradient(cnf, point)
    next_point, _, displacements = bias_step(cnf, point, beta)
    violations = kkt_violations(point, derivatives)
    map_displacement = tuple(next_point[i] - point[i] for i in range(cnf.n_vars))
    return {
        "gradient": point_text(derivatives),
        "kkt_violations": point_text(violations),
        "max_kkt_violation": fraction_data(max_abs(violations)),
        "kkt_stationary": all(value == 0 for value in violations),
        "max_unprojected_displacement": fraction_data(max_abs(displacements)),
        "max_map_displacement": fraction_data(max_abs(map_displacement)),
        "map_stationary": next_point == point,
        "note": "Map stationarity and box-KKT stationarity are distinct at bias-killed boundaries.",
    }


def run_dynamics(
    cnf: CNF,
    beta: Any,
    max_steps: int,
    sat: bool,
) -> dict[str, Any]:
    """Run one exact bounded trajectory from p=(1/2,...,1/2)."""
    exact_beta = as_fraction(beta)
    if exact_beta <= 0:
        raise ValueError("grid beta values must be positive")
    if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")

    initial = tuple(Fraction(1, 2) for _ in range(cnf.n_vars))
    point = initial
    current_f = evaluate(cnf, point)
    steps = 0
    first_entry: Optional[int] = None
    stop_reason: Optional[str] = None
    trace: list[dict[str, Any]] = []

    minimum_f = current_f
    minimum_step = 0
    minimum_point = point

    while True:
        trace.append({"step": steps, "F": fraction_data(current_f)})
        if current_f < minimum_f:
            minimum_f = current_f
            minimum_step = steps
            minimum_point = point

        if current_f < 1:
            first_entry = steps
            stop_reason = "F_LT_1" if sat else "FALSE_ACCEPTANCE_UNSAT_F_LT_1"
            break
        if steps >= max_steps:
            stop_reason = "STEP_LIMIT"
            break

        next_point, _, _ = bias_step(cnf, point, exact_beta)
        if next_point == point:
            stop_reason = "MAP_STATIONARY"
            break
        point = next_point
        steps += 1
        current_f = evaluate(cnf, point)

    assert stop_reason is not None
    false_acceptance = not sat and first_entry is not None
    if sat:
        if first_entry is not None:
            outcome = "SAT_ENTERED_F_LT_1"
        elif stop_reason == "MAP_STATIONARY":
            outcome = "SAT_STATIONARY_FAILURE"
        else:
            outcome = "SAT_STEP_LIMIT_FAILURE"
    else:
        outcome = "UNSAT_FALSE_ACCEPTANCE" if false_acceptance else "UNSAT_LOWER_BOUND_HELD"

    check_points = [(0, initial)]
    if steps != 0 or point != initial:
        check_points.append((steps, point))
    checks = []
    for check_step, check_point in check_points:
        report = gradient_evaluation_check(cnf, check_point)
        report["step"] = check_step
        checks.append(report)
    if not all(report["passed"] for report in checks):
        raise AssertionError("omitted-product derivative failed an exact evaluation check")

    return {
        "beta": fraction_text(exact_beta),
        "initial_p": point_text(initial),
        "initial_F": fraction_data(evaluate(cnf, initial)),
        "steps_executed": steps,
        "step_limit": max_steps,
        "stop_reason": stop_reason,
        "outcome": outcome,
        "first_step_F_lt_1": first_entry,
        "first_F_lt_1": (
            fraction_data(current_f) if first_entry is not None else None
        ),
        "min_F": fraction_data(minimum_f),
        "min_step": minimum_step,
        "min_p": point_text(minimum_point),
        "final_F": fraction_data(current_f),
        "final_p": point_text(point),
        "stationarity": stationarity_report(cnf, point, exact_beta),
        "gradient_evaluation_checks": checks,
        "F_trace": trace,
        "acceptance_rule": "Exact Fraction F<1 only; no floating tolerance or rounding acceptance.",
    }


def _run_brief(run: dict[str, Any]) -> dict[str, Any]:
    """Exact fields used in falsifier and family summaries."""
    return {
        "beta": run["beta"],
        "steps_executed": run["steps_executed"],
        "stop_reason": run["stop_reason"],
        "outcome": run["outcome"],
        "first_step_F_lt_1": run["first_step_F_lt_1"],
        "min_F": run["min_F"],
        "min_step": run["min_step"],
        "final_F": run["final_F"],
        "final_p": run["final_p"],
        "stationarity": run["stationarity"],
    }


def run_grid(
    case_documents: Sequence[dict[str, Any]],
    betas: Sequence[Any] = DEFAULT_BETAS,
    max_steps: int = 5,
    max_variables: int = 20,
) -> dict[str, Any]:
    """Run the complete deterministic grid and independently verify every case."""
    exact_betas = tuple(as_fraction(beta) for beta in betas)
    if not exact_betas or any(beta <= 0 for beta in exact_betas):
        raise ValueError("the beta grid must be nonempty and positive")

    cases: list[dict[str, Any]] = []
    flat_runs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for raw_case in case_documents:
        cnf = CNF.from_raw(raw_case["clauses"], raw_case.get("n_vars"))
        names, tested = enumerate_names(cnf, max_variables=max_variables)
        sat = bool(names)
        if "expected_sat" in raw_case and sat != raw_case["expected_sat"]:
            raise AssertionError(f"SAT metadata mismatch in {raw_case['name']}")
        if "expected_name_count" in raw_case and len(names) != raw_case["expected_name_count"]:
            raise AssertionError(f"Name-count mismatch in {raw_case['name']}")
        if "expected_names" in raw_case and set(names) != set(raw_case["expected_names"]):
            raise AssertionError(f"Name-set mismatch in {raw_case['name']}")

        uniform = tuple(Fraction(1, 2) for _ in range(cnf.n_vars))
        report: dict[str, Any] = {
            "name": raw_case["name"],
            "family": raw_case.get("family", "unspecified"),
            "description": raw_case.get("description", ""),
            "n_vars": cnf.n_vars,
            "raw_clause_count": len(raw_case["clauses"]),
            "normalized_clauses": cnf.to_json(),
            "non_tautological_clause_count": sum(
                not clause.tautological for clause in cnf.clauses
            ),
            "tautological_clause_count": sum(
                clause.tautological for clause in cnf.clauses
            ),
            "normalized_literal_count": sum(
                len(clause.literals) for clause in cnf.clauses
            ),
            "sat": sat,
            "name_count": len(names),
            "names": names,
            "sat_oracle": {
                "method": "independent exhaustive Boolean bit-mask enumeration",
                "assignments_tested": tested,
                "assignment_space_size": 1 << cnf.n_vars,
                "max_variables": max_variables,
                "complexity_scope": "bounded exponential oracle, not a polynomial-time tape computation",
            },
            "uniform_F": fraction_data(evaluate(cnf, uniform)),
            "uniform_gradient": point_text(gradient(cnf, uniform)),
            "runs": [],
        }
        for beta in exact_betas:
            run = run_dynamics(cnf, beta, max_steps=max_steps, sat=sat)
            report["runs"].append(run)
            flat_runs.append((report, run))
        cases.append(report)

    sat_runs = [(case, run) for case, run in flat_runs if case["sat"]]
    unsat_runs = [(case, run) for case, run in flat_runs if not case["sat"]]
    sat_entered = [(case, run) for case, run in sat_runs if run["first_step_F_lt_1"] is not None]
    sat_failed = [(case, run) for case, run in sat_runs if run["first_step_F_lt_1"] is None]
    stationary_failed = [
        (case, run)
        for case, run in sat_failed
        if run["stop_reason"] == "MAP_STATIONARY"
    ]
    step_limit_failed = [
        (case, run)
        for case, run in sat_failed
        if run["stop_reason"] == "STEP_LIMIT"
    ]
    false_acceptances = [
        (case, run)
        for case, run in unsat_runs
        if run["first_step_F_lt_1"] is not None
    ]
    gradient_check_count = sum(
        len(run["gradient_evaluation_checks"]) for _, run in flat_runs
    )

    falsifiers: list[dict[str, Any]] = []
    for case, run in sat_failed:
        exact_kind = (
            "exact_stationary_SAT_falsifier"
            if run["stop_reason"] == "MAP_STATIONARY"
            else "exact_bounded_horizon_SAT_falsifier"
        )
        falsifiers.append(
            {
                "kind": exact_kind,
                "case": case["name"],
                "family": case["family"],
                "scope": (
                    "Falsifies entry into F<1 for this exact map and beta from uniform p."
                    if run["stop_reason"] == "MAP_STATIONARY"
                    else "Falsifies entry only within this finite step limit; does not prove nonconvergence."
                ),
                "witness": _run_brief(run),
            }
        )
    for case, run in false_acceptances:
        falsifiers.append(
            {
                "kind": "UNSAT_false_acceptance_implementation_falsifier",
                "case": case["name"],
                "family": case["family"],
                "scope": "Must be empty in a correct run: UNSAT implies F>=1 everywhere in the box.",
                "witness": _run_brief(run),
            }
        )

    # Prefer an exact fixed-point family over mere finite-horizon failures.
    family_groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    source = stationary_failed if stationary_failed else sat_failed
    for case, run in source:
        family_groups.setdefault(case["family"], []).append((case, run))
    most_informative: Optional[dict[str, Any]] = None
    if family_groups:
        family, group = max(
            family_groups.items(), key=lambda item: (len(item[1]), item[0])
        )
        most_informative = {
            "family": family,
            "classification": (
                "exact stationary SAT failure"
                if stationary_failed
                else "exact bounded-horizon SAT failure"
            ),
            "run_count": len(group),
            "betas": sorted({run["beta"] for _, run in group}, key=Fraction),
            "why_informative": (
                "The exact gradient and exact next-step displacement are zero at the recorded "
                "point with F>=1, so additional steps cannot change the result for that run."
                if stationary_failed
                else "The witness is limited to the declared finite horizon and is not a convergence claim."
            ),
            "local_minimum_claimed": False,
            "witnesses": [
                {"case": case["name"], **_run_brief(run)} for case, run in group
            ],
        }

    summary = {
        "case_count": len(cases),
        "run_count": len(flat_runs),
        "sat_case_count": sum(case["sat"] for case in cases),
        "unsat_case_count": sum(not case["sat"] for case in cases),
        "sat_run_count": len(sat_runs),
        "unsat_run_count": len(unsat_runs),
        "sat_runs_entered_F_lt_1": len(sat_entered),
        "sat_runs_never_entered_F_lt_1": len(sat_failed),
        "sat_stationary_failure_count": len(stationary_failed),
        "sat_step_limit_failure_count": len(step_limit_failed),
        "unsat_runs_with_F_lt_1_false_acceptance": len(false_acceptances),
        "unsat_runs_respecting_F_gte_1": len(unsat_runs) - len(false_acceptances),
        "map_stationary_final_run_count": sum(
            run["stationarity"]["map_stationary"] for _, run in flat_runs
        ),
        "kkt_stationary_final_run_count": sum(
            run["stationarity"]["kkt_stationary"] for _, run in flat_runs
        ),
        "gradient_evaluation_check_count": gradient_check_count,
        "gradient_evaluation_failures": 0,
        "exact_falsifier_count": len(falsifiers),
    }

    return {
        "schema_version": 1,
        "model": {
            "cost": "F(p)=sum over input clauses of products of normalized literal failure probabilities",
            "positive_literal_failure": "1-p_i",
            "negative_literal_failure": "p_i",
            "duplicate_literals": "collapsed within each clause",
            "duplicate_clauses": "retained with additive multiplicity",
            "complementary_clause": "TAUTOLOGY with identically zero cost and derivative",
            "empty_clause_failure": "1",
            "step": "p_i'=clip(p_i-beta*p_i*(1-p_i)*partial_i F(p),0,1), simultaneously",
            "projection": "exact coordinate-wise clipping to [0,1] after the unprojected update",
            "start": "p_i=1/2 for every variable",
            "arithmetic": "fractions.Fraction throughout all dynamics and acceptance decisions",
            "approx_decimals": "display only, never used for comparisons",
            "F_trace": "exact value at the start and after every executed step, through the final point",
            "stationarity": "both exact bias-map fixed point and exact box-KKT residual are reported",
        },
        "scope": {
            "max_steps_per_run": max_steps,
            "betas": [fraction_text(beta) for beta in exact_betas],
            "enumeration_oracle": "exhaustive 2^n, hard-capped at n=20 for this suite",
            "limitations": [
                "No polynomial-time tape computation is claimed or implemented.",
                "No P=NP or P!=NP claim follows.",
                "No Lean proof or general convergence theorem follows from these numerics.",
                "STEP_LIMIT failure is not evidence of asymptotic nonconvergence.",
            ],
        },
        "summary": summary,
        "most_informative_failure": most_informative,
        "exact_falsifiers": falsifiers,
        "unsat_exact_minima": [
            {
                "case": case["name"],
                "beta": run["beta"],
                "min_step": run["min_step"],
                "min_F": run["min_F"],
                "min_p": run["min_p"],
                "below_one": Fraction(run["min_F"]["fraction"]) < 1,
                "certificate": "UNSAT was independently enumerated; every trace comparison used exact Fraction arithmetic.",
            }
            for case, run in unsat_runs
        ],
        "cases": cases,
    }


def load_cases(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("cases"), list):
        raise ValueError("case JSON must be an object with a cases list")
    return document["cases"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--cases", type=Path, default=base / "casos_vies.json")
    parser.add_argument("--output", type=Path, default=base / "resultado_vies.json")
    parser.add_argument(
        "--betas",
        default=",".join(fraction_text(beta) for beta in DEFAULT_BETAS),
        help="comma-separated exact rationals (default: 1/64,1/16,1/4,1/2,1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="exact updates per run (default: 5; large horizons can explode rational size)",
    )
    parser.add_argument("--max-variables", type=int, default=20)
    args = parser.parse_args(argv)

    try:
        betas = [as_fraction(text.strip()) for text in args.betas.split(",") if text.strip()]
        result = run_grid(
            load_cases(args.cases),
            betas=betas,
            max_steps=args.max_steps,
            max_variables=args.max_variables,
        )
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except Exception as error:
        print(f"BENCH_INTERNAL_ERROR: {type(error).__name__}: {error}")
        print("EXIT_CODE=2")
        return 2

    print("E3 bias-dynamics exact bench")
    print(f"cases={len(result['cases'])} max_steps={args.max_steps} betas={result['scope']['betas']}")
    print("All acceptance decisions and derivative checks use exact Fraction arithmetic.")
    for case in result["cases"]:
        print(
            f"CASE {case['name']}: n={case['n_vars']} clauses={case['raw_clause_count']} "
            f"SAT={case['sat']} Names={case['name_count']} "
            f"uniform_F={case['uniform_F']['fraction']}"
        )
        for run in case["runs"]:
            print(
                f"  beta={run['beta']} outcome={run['outcome']} steps={run['steps_executed']} "
                f"first_F_lt_1={run['first_step_F_lt_1']} "
                f"minF~={run['min_F']['approx_decimal']} "
                f"finalF~={run['final_F']['approx_decimal']} "
                f"map_stationary={run['stationarity']['map_stationary']}"
            )
    print("SUMMARY " + json.dumps(result["summary"], sort_keys=True))
    failure = result["most_informative_failure"]
    if failure is not None:
        print(
            f"MOST_INFORMATIVE_FAILURE family={failure['family']} "
            f"classification={failure['classification']} runs={failure['run_count']}"
        )
        for witness in failure["witnesses"]:
            if witness["stop_reason"] == "MAP_STATIONARY":
                print(
                    f"  EXACT_FALSIFIER case={witness['case']} beta={witness['beta']} "
                    f"F={witness['final_F']['fraction']} p={witness['final_p']} "
                    f"gradient={witness['stationarity']['gradient']} steps={witness['steps_executed']}"
                )
    print(f"WROTE {args.output}")

    summary = result["summary"]
    if summary["unsat_runs_with_F_lt_1_false_acceptance"]:
        print("EXIT_CODE=2 (UNSAT false acceptance is an implementation falsifier)")
        return 2
    if summary["sat_runs_never_entered_F_lt_1"]:
        print("EXIT_CODE=1 (visible SAT dynamics failure; test infrastructure itself can still pass)")
        return 1
    print("EXIT_CODE=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
