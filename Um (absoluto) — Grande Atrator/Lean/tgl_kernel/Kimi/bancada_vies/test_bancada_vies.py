#!/usr/bin/env python3
"""Stdlib unittest suite for the exact E3 bias-dynamics bench."""

from __future__ import annotations

import contextlib
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest

import bancada_vies as bench
import casos_vies as cases


HALF = Fraction(1, 2)


def uniform(cnf: bench.CNF) -> list[Fraction]:
    return [HALF] * cnf.n_vars


class NormalizationTests(unittest.TestCase):
    def test_repeated_literal_is_not_squared(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True], [0, True]]])
        self.assertEqual(cnf.clauses[0].literals, ((0, True),))
        self.assertEqual(bench.evaluate(cnf, [Fraction(1, 4)]), Fraction(3, 4))
        self.assertEqual(bench.gradient(cnf, [Fraction(1, 4)]), (Fraction(-1),))

    def test_duplicate_clauses_keep_additive_multiplicity(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True]], [[0, True]]])
        self.assertEqual(len(cnf.clauses), 2)
        self.assertEqual(bench.evaluate(cnf, [Fraction(1, 4)]), Fraction(3, 2))
        self.assertEqual(bench.gradient(cnf, [Fraction(1, 4)]), (Fraction(-2),))

    def test_complementary_clause_has_zero_cost_and_derivative(self) -> None:
        cnf = bench.CNF.from_raw(
            [[[0, True], [1, True], [0, False], [0, True]]], n_vars=2
        )
        self.assertTrue(cnf.clauses[0].tautological)
        for point in ([HALF, HALF], [Fraction(1, 7), Fraction(6, 7)], [0, 1]):
            self.assertEqual(bench.evaluate(cnf, point), 0)
            self.assertEqual(bench.gradient(cnf, point), (0, 0))
            check = bench.gradient_evaluation_check(cnf, point)
            self.assertTrue(check["passed"])

    def test_empty_clause_and_empty_formula(self) -> None:
        empty_clause = bench.CNF.from_raw([[]], n_vars=2)
        empty_formula = bench.CNF.from_raw([], n_vars=2)
        self.assertEqual(bench.evaluate(empty_clause, [HALF, HALF]), 1)
        self.assertEqual(bench.gradient(empty_clause, [HALF, HALF]), (0, 0))
        self.assertEqual(bench.evaluate(empty_formula, [HALF, HALF]), 0)
        self.assertEqual(bench.enumerate_names(empty_clause)[0], [])
        self.assertEqual(len(bench.enumerate_names(empty_formula)[0]), 4)

    def test_exact_signed_products(self) -> None:
        # The sole clause fails with (1-p_0)*p_1.
        cnf = bench.CNF.from_raw([[[0, True], [1, False]]])
        point = [Fraction(1, 3), Fraction(2, 5)]
        self.assertEqual(bench.evaluate(cnf, point), Fraction(4, 15))
        self.assertEqual(
            bench.gradient(cnf, point), (Fraction(-2, 5), Fraction(2, 3))
        )

    def test_assignment_expectation_identity_with_raw_redundancy(self) -> None:
        cnf = bench.CNF.from_raw(
            [
                [[0, True], [0, True], [1, False]],
                [[0, True], [1, False]],
                [[0, True], [0, False]],
            ],
            n_vars=2,
        )
        point = [Fraction(1, 3), Fraction(2, 5)]
        self.assertEqual(
            bench.evaluate(cnf, point), bench.assignment_weighted_cost(cnf, point)
        )

    def test_binary_floats_are_rejected_as_exact_inputs(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True]]])
        with self.assertRaises(ValueError):
            bench.evaluate(cnf, [0.5])
        with self.assertRaises(ValueError):
            bench.as_fraction(0.5)


class FormulaDaMediaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cnf = bench.CNF.from_raw(cases.formula_da_media(), n_vars=5)

    def test_pr47_shape_names_and_uniform_values(self) -> None:
        self.assertEqual(self.cnf.n_vars, 5)
        self.assertEqual(len(self.cnf.clauses), 7)
        names, tested = bench.enumerate_names(self.cnf)
        self.assertEqual(tested, 32)
        self.assertEqual(len(names), 8)
        self.assertEqual(set(names), set(cases.FORMULA_DA_MEDIA_NAMES))
        self.assertEqual(bench.evaluate(self.cnf, uniform(self.cnf)), Fraction(11, 8))
        self.assertEqual(
            bench.gradient(self.cnf, uniform(self.cnf)),
            tuple(Fraction(text) for text in ("-7/8", "0", "7/8", "-5/4", "5/4")),
        )

    def test_gradient_matches_exact_evaluations_away_from_uniform(self) -> None:
        for point in (
            [Fraction(1, 5), Fraction(2, 7), Fraction(3, 7), Fraction(4, 9), Fraction(5, 11)],
            [Fraction(0), Fraction(1), Fraction(1, 3), Fraction(2, 3), Fraction(1)],
        ):
            check = bench.gradient_evaluation_check(self.cnf, point)
            self.assertTrue(check["passed"], check)
            self.assertEqual(check["max_abs_error"]["fraction"], "0")

    def test_first_manual_step(self) -> None:
        updated, derivatives, displacement = bench.bias_step(
            self.cnf, uniform(self.cnf), Fraction(1, 4)
        )
        self.assertEqual(
            derivatives,
            tuple(Fraction(text) for text in ("-7/8", "0", "7/8", "-5/4", "5/4")),
        )
        self.assertEqual(
            displacement,
            tuple(Fraction(text) for text in ("7/128", "0", "-7/128", "5/64", "-5/64")),
        )
        self.assertEqual(
            updated,
            tuple(Fraction(text) for text in ("71/128", "1/2", "57/128", "37/64", "27/64")),
        )


class ParityTests(unittest.TestCase):
    def test_anchored_even_parity_has_exactly_one_name(self) -> None:
        for n in (2, 3, 4):
            with self.subTest(n=n):
                cnf = bench.CNF.from_raw(cases.unique_even_parity(n), n_vars=n)
                names, tested = bench.enumerate_names(cnf)
                self.assertEqual(tested, 1 << n)
                self.assertEqual(names, ["0" * n])
                self.assertEqual(len(cnf.clauses), (1 << (n - 1)) + n - 1)
                self.assertEqual(
                    bench.evaluate(cnf, uniform(cnf)), Fraction(n, 2)
                )
                expected_gradient = (Fraction(1),) * (n - 1) + (Fraction(0),)
                self.assertEqual(bench.gradient(cnf, uniform(cnf)), expected_gradient)

    def test_unanchored_parity_is_not_falsely_called_unique(self) -> None:
        for n in (2, 3, 4):
            cnf = bench.CNF.from_raw(cases.even_parity_clauses(n), n_vars=n)
            names, _ = bench.enumerate_names(cnf)
            self.assertEqual(len(names), 1 << (n - 1))


class PigeonholeTests(unittest.TestCase):
    def test_php_3_2_exhaustive_unsat_and_uniform_exact_values(self) -> None:
        cnf = bench.CNF.from_raw(cases.php(3, 2), n_vars=6)
        names, tested = bench.enumerate_names(cnf)
        self.assertEqual((names, tested), ([], 64))
        self.assertEqual(len(cnf.clauses), 9)
        self.assertEqual(bench.evaluate(cnf, uniform(cnf)), Fraction(9, 4))
        self.assertEqual(bench.gradient(cnf, uniform(cnf)), (HALF,) * 6)

    def test_php_5_4_exhaustive_unsat_and_uniform_exact_values(self) -> None:
        cnf = bench.CNF.from_raw(cases.php(5, 4), n_vars=20)
        names, tested = bench.enumerate_names(cnf)
        self.assertEqual((names, tested), ([], 1 << 20))
        self.assertEqual(len(cnf.clauses), 45)
        self.assertEqual(bench.evaluate(cnf, uniform(cnf)), Fraction(165, 16))
        self.assertEqual(bench.gradient(cnf, uniform(cnf)), (Fraction(15, 8),) * 20)

    def test_php_3_2_matches_assignment_expectation(self) -> None:
        cnf = bench.CNF.from_raw(cases.php(3, 2), n_vars=6)
        point = [Fraction((i % 5) + 1, 7) for i in range(6)]
        exact = bench.evaluate(cnf, point)
        self.assertEqual(exact, bench.assignment_weighted_cost(cnf, point))
        self.assertGreaterEqual(exact, 1)

    def test_short_exact_php_trajectories_never_accept(self) -> None:
        for pigeons, holes in ((3, 2), (5, 4)):
            cnf = bench.CNF.from_raw(cases.php(pigeons, holes), n_vars=pigeons * holes)
            run = bench.run_dynamics(cnf, Fraction(1, 2), max_steps=3, sat=False)
            self.assertIsNone(run["first_step_F_lt_1"])
            self.assertEqual(run["outcome"], "UNSAT_LOWER_BOUND_HELD")
            self.assertTrue(
                all(Fraction(item["F"]["fraction"]) >= 1 for item in run["F_trace"])
            )


class DynamicsTests(unittest.TestCase):
    def test_projection_clips_both_boundaries_exactly(self) -> None:
        positive = bench.CNF.from_raw([[[0, True]]])
        negative = bench.CNF.from_raw([[[0, False]]])
        self.assertEqual(
            bench.bias_step(positive, [Fraction(1, 4)], 16)[0], (Fraction(1),)
        )
        self.assertEqual(
            bench.bias_step(negative, [Fraction(3, 4)], 16)[0], (Fraction(0),)
        )

    def test_map_stationarity_is_not_misreported_as_kkt(self) -> None:
        positive = bench.CNF.from_raw([[[0, True]]])
        report = bench.stationarity_report(positive, (Fraction(0),), Fraction(1))
        self.assertTrue(report["map_stationary"])
        self.assertFalse(report["kkt_stationary"])
        self.assertEqual(report["max_kkt_violation"]["fraction"], "1")
        self.assertEqual(report["max_map_displacement"]["fraction"], "0")

    def test_zero_step_success_is_recorded(self) -> None:
        positive = bench.CNF.from_raw([[[0, True]]])
        run = bench.run_dynamics(positive, 1, max_steps=12, sat=True)
        self.assertEqual(run["first_step_F_lt_1"], 0)
        self.assertEqual(run["steps_executed"], 0)
        self.assertEqual(len(run["F_trace"]), 1)
        self.assertEqual(run["first_F_lt_1"]["fraction"], "1/2")

    def test_independent_parities_are_exact_stationary_sat_failures(self) -> None:
        cnf = bench.CNF.from_raw(cases.independent_even_parities(2), n_vars=4)
        names, _ = bench.enumerate_names(cnf)
        self.assertEqual(len(names), 4)
        for beta in bench.DEFAULT_BETAS:
            with self.subTest(beta=beta):
                run = bench.run_dynamics(cnf, beta, max_steps=12, sat=True)
                self.assertEqual(run["outcome"], "SAT_STATIONARY_FAILURE")
                self.assertEqual(run["steps_executed"], 0)
                self.assertIsNone(run["first_step_F_lt_1"])
                self.assertEqual(run["final_F"]["fraction"], "1")
                self.assertEqual(run["final_p"], ["1/2"] * 4)
                self.assertEqual(run["stationarity"]["gradient"], ["0"] * 4)
                self.assertTrue(run["stationarity"]["map_stationary"])
                self.assertTrue(run["stationarity"]["kkt_stationary"])

    def test_bounded_grid_summary_and_exact_falsifiers(self) -> None:
        case = {
            "name": "two_blocks",
            "family": "IndependentEvenParityBlocks",
            "n_vars": 4,
            "clauses": cases.independent_even_parities(2),
            "expected_sat": True,
            "expected_name_count": 4,
        }
        result = bench.run_grid([case], betas=[Fraction(1, 64), 1], max_steps=2)
        self.assertEqual(result["summary"]["run_count"], 2)
        self.assertEqual(result["summary"]["sat_stationary_failure_count"], 2)
        self.assertEqual(result["summary"]["exact_falsifier_count"], 2)
        self.assertEqual(result["summary"]["gradient_evaluation_failures"], 0)
        self.assertEqual(result["most_informative_failure"]["run_count"], 2)

    def test_cli_preserves_sat_failure_as_exit_one(self) -> None:
        case = {
            "name": "two_blocks",
            "family": "IndependentEvenParityBlocks",
            "n_vars": 4,
            "clauses": cases.independent_even_parities(2),
            "expected_sat": True,
            "expected_name_count": 4,
        }
        base = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=base, prefix=".cli_test_") as directory:
            root = Path(directory)
            case_path = root / "cases.json"
            output_path = root / "result.json"
            case_path.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                return_code = bench.main(
                    [
                        "--cases",
                        str(case_path),
                        "--output",
                        str(output_path),
                        "--max-steps",
                        "2",
                    ]
                )
            self.assertEqual(return_code, 1)
            self.assertIn("EXIT_CODE=1", output.getvalue())
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["summary"]["sat_runs_never_entered_F_lt_1"], 5)


class FullSuiteSmokeTest(unittest.TestCase):
    def test_all_required_cases_one_step_with_no_unsat_acceptance(self) -> None:
        result = bench.run_grid(cases.build_cases(), max_steps=1)
        self.assertEqual(result["summary"]["case_count"], 8)
        self.assertEqual(result["summary"]["run_count"], 40)
        self.assertEqual(result["summary"]["sat_case_count"], 6)
        self.assertEqual(result["summary"]["unsat_case_count"], 2)
        self.assertEqual(result["summary"]["unsat_runs_with_F_lt_1_false_acceptance"], 0)
        self.assertEqual(result["summary"]["unsat_runs_respecting_F_gte_1"], 10)
        self.assertEqual(result["summary"]["gradient_evaluation_failures"], 0)
        self.assertGreaterEqual(result["summary"]["sat_stationary_failure_count"], 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
