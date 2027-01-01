#!/usr/bin/env python3
"""Stdlib unittest suite for exact Taylor-order product-wave experiments."""

from __future__ import annotations

from fractions import Fraction
import json
import unittest

import bancada_vies as bench
import bancada_vies_ordem as wave
import casos_vies as cases


HALF = Fraction(1, 2)


def uniform(cnf: bench.CNF) -> tuple[Fraction, ...]:
    return (HALF,) * cnf.n_vars


class TaylorPolynomialTests(unittest.TestCase):
    def test_exactness_when_order_reaches_cost(self) -> None:
        for cost in range(9):
            for beta in (Fraction(1, 4), HALF, Fraction(1), Fraction(3, 2)):
                for order in (cost, cost + 3):
                    with self.subTest(cost=cost, beta=beta, order=order):
                        self.assertEqual(
                            wave.taylor_weight(beta, cost, order),
                            (1 - beta) ** cost,
                        )

    def test_low_order_binomial_values(self) -> None:
        beta = Fraction(2, 5)
        self.assertEqual(wave.taylor_weight(beta, 4, 0), 1)
        self.assertEqual(wave.taylor_weight(beta, 4, 1), 1 - 4 * beta)
        self.assertEqual(
            wave.taylor_weight(beta, 4, 2), 1 - 4 * beta + 6 * beta**2
        )
        self.assertEqual(wave.taylor_weight(1, 0, 0), 1)
        self.assertEqual(wave.taylor_weight(1, 5, 5), 0)

    def test_invalid_order_and_cost_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            wave.taylor_weight(HALF, -1, 2)
        with self.assertRaises(ValueError):
            wave.taylor_weight(HALF, 1, -1)
        with self.assertRaises(ValueError):
            wave.taylor_weight(0.5, 1, 1)


class ExactProjectionTests(unittest.TestCase):
    def test_beta_zero_recovers_the_original_product_point(self) -> None:
        cnf = bench.CNF.from_raw(cases.formula_da_media(), n_vars=5)
        point = tuple(Fraction(i + 1, 7) for i in range(5))
        result = wave.product_wave_step(cnf, point, 0, 3)
        self.assertEqual(result.total_mass, 1)
        self.assertEqual(result.unclipped_point, point)
        self.assertEqual(result.point, point)
        self.assertEqual(result.clipped_coordinates, ())

    def test_one_variable_exact_conditional_probability(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True]]])
        result = wave.product_wave_step(cnf, [Fraction(1, 3)], Fraction(1, 4), 1)
        # True mass=1/3; false mass=(2/3)*(3/4)=1/2; Z=5/6.
        self.assertEqual(result.total_mass, Fraction(5, 6))
        self.assertEqual(result.true_numerators, (Fraction(1, 3),))
        self.assertEqual(result.unclipped_point, (Fraction(2, 5),))
        self.assertEqual(result.point, (Fraction(2, 5),))

    def test_clip_occurs_only_after_exact_projection(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True]]])
        result = wave.product_wave_step(cnf, [HALF], Fraction(3, 2), 1)
        self.assertEqual(result.total_mass, Fraction(1, 4))
        self.assertEqual(result.unclipped_point, (Fraction(2),))
        self.assertEqual(result.point, (Fraction(1),))
        self.assertEqual(result.clipped_coordinates, (0,))
        self.assertEqual(result.clip_adjustments, (Fraction(-1),))

    def test_zero_denominator_raises_and_run_fails_closed(self) -> None:
        cnf = bench.CNF.from_raw([[]], n_vars=1)
        with self.assertRaises(wave.ZeroDenominatorError) as caught:
            wave.product_wave_step(cnf, [HALF], 1, 1)
        self.assertEqual(caught.exception.beta, 1)
        self.assertEqual(caught.exception.order, 1)

        run = wave.run_dynamics(cnf, 1, 1, max_steps=5, sat=False)
        self.assertEqual(run["stop_reason"], "ZERO_DENOMINATOR")
        self.assertEqual(run["outcome"], "UNSAT_ZERO_DENOMINATOR_LOWER_BOUND_HELD")
        self.assertEqual(run["steps_executed"], 0)
        self.assertIsNone(run["first_step_F_lt_1"])
        self.assertFalse(run["false_acceptance"])
        self.assertEqual(run["final_p"], ["1/2"])
        self.assertEqual(run["zero_denominator"]["total_mass"], "0")
        self.assertEqual(len(run["F_trace"]), 1)

    def test_enumeration_cap_rejects_large_php_before_running(self) -> None:
        cnf = bench.CNF.from_raw(cases.php(5, 4), n_vars=20)
        with self.assertRaises(ValueError):
            wave.build_assignment_table(cnf, max_variables=8)


class OrderOneCompatibilityTests(unittest.TestCase):
    def test_simple_exact_residual_and_legacy_linearization(self) -> None:
        cnf = bench.CNF.from_raw([[[0, True]]])
        comparison = wave.order_one_comparison(cnf, [HALF], 1)
        self.assertTrue(comparison["linear_term_matches_existing_map"])
        self.assertTrue(comparison["identity_passed"])
        self.assertFalse(comparison["exact_unclipped_map_matches_legacy"])
        self.assertEqual(comparison["wave_unclipped_p"], ["1"])
        self.assertEqual(comparison["legacy_unclipped_p"], ["3/4"])
        self.assertEqual(comparison["actual_residual"], ["1/4"])
        self.assertEqual(comparison["expected_residual"], ["1/4"])
        self.assertEqual(comparison["identity_errors"], ["0"])

    def test_order_one_linear_equivalence_on_small_cases(self) -> None:
        documents = [
            (cases.formula_da_media(), 5),
            (cases.unique_even_parity(2), 2),
            (cases.unique_even_parity(3), 3),
            (cases.independent_even_parities(2), 4),
            (cases.independent_even_parities(3), 6),
            (cases.php(3, 2), 6),
        ]
        for raw, n_vars in documents:
            with self.subTest(n_vars=n_vars, clauses=len(raw)):
                cnf = bench.CNF.from_raw(raw, n_vars=n_vars)
                comparison = wave.order_one_comparison(
                    cnf, uniform(cnf), Fraction(1, 4)
                )
                self.assertTrue(comparison["linear_term_matches_existing_map"])
                self.assertTrue(comparison["identity_passed"])
                self.assertEqual(
                    comparison["identity_errors"], ["0"] * cnf.n_vars
                )


class BoundedDynamicsTests(unittest.TestCase):
    def test_php_has_no_false_acceptance_for_any_order_or_beta(self) -> None:
        cnf = bench.CNF.from_raw(cases.php(3, 2), n_vars=6)
        names, tested = bench.enumerate_names(cnf, max_variables=8)
        self.assertEqual((names, tested), ([], 64))
        table = wave.build_assignment_table(cnf, max_variables=8)
        for order in wave.DEFAULT_ORDERS:
            for beta in wave.DEFAULT_BETAS:
                with self.subTest(order=order, beta=beta):
                    run = wave.run_dynamics(
                        cnf,
                        order,
                        beta,
                        max_steps=4,
                        sat=False,
                        table=table,
                    )
                    self.assertIsNone(run["first_step_F_lt_1"])
                    self.assertFalse(run["false_acceptance"])
                    self.assertNotEqual(run["outcome"], "UNSAT_FALSE_ACCEPTANCE")
                    self.assertTrue(
                        all(
                            Fraction(item["F"]["fraction"]) >= 1
                            for item in run["F_trace"]
                        )
                    )

    def test_independent_parity_blocks_never_escape_uniform(self) -> None:
        for blocks in (2, 3):
            cnf = bench.CNF.from_raw(
                cases.independent_even_parities(blocks), n_vars=2 * blocks
            )
            table = wave.build_assignment_table(cnf, max_variables=8)
            for order in wave.DEFAULT_ORDERS:
                for beta in wave.DEFAULT_BETAS:
                    with self.subTest(blocks=blocks, order=order, beta=beta):
                        run = wave.run_dynamics(
                            cnf,
                            order,
                            beta,
                            max_steps=4,
                            sat=True,
                            table=table,
                        )
                        self.assertFalse(run["escaped_uniform"])
                        self.assertIsNone(run["first_nonuniform_step"])
                        self.assertEqual(run["steps_executed"], 0)
                        self.assertIn(
                            run["stop_reason"], ("MAP_STATIONARY", "ZERO_DENOMINATOR")
                        )
                        self.assertEqual(run["final_p"], ["1/2"] * (2 * blocks))

    def test_full_small_grid_is_deterministic(self) -> None:
        first = wave.run_grid(wave.experiment_cases(), max_steps=2)
        second = wave.run_grid(wave.experiment_cases(), max_steps=2)
        self.assertEqual(
            json.dumps(first, ensure_ascii=False, sort_keys=True),
            json.dumps(second, ensure_ascii=False, sort_keys=True),
        )
        self.assertEqual(first["summary"]["case_count"], 6)
        self.assertEqual(first["summary"]["run_count"], 54)
        self.assertEqual(first["summary"]["order_one_linear_check_failures"], 0)
        self.assertEqual(first["summary"]["unsat_runs_with_F_lt_1_false_acceptance"], 0)
        self.assertEqual(first["summary"]["parity_uniform_escape_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
