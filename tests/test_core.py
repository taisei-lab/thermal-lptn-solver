import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lptn_core import (Material, calc_resistance_mm, floating_nodes, solve_steady,
                       solve_transient, step_count)


class ResistanceTest(unittest.TestCase):
    def setUp(self):
        self.al = Material("Al", 200, 2700, 900)

    def test_series_with_contact(self):
        # 10mm/(200*1e-4) = 0.5 K/W を2つ + 接触 1e-4/1e-4 = 1.0 K/W
        r = calc_resistance_mm(100, 10, 10, self.al, self.al, contact_resistance=1e-4)
        self.assertAlmostEqual(r, 2.0)

    def test_anisotropic_axis(self):
        m = Material("PG", 0, 2200, 700, mode="Anisotropic", kx=100, ky=200, kz=10)
        self.assertAlmostEqual(calc_resistance_mm(100, 10, 0, m, self.al, "X"), 1.0)
        self.assertAlmostEqual(calc_resistance_mm(100, 10, 0, m, self.al, "Z"), 10.0)
        with self.assertRaises(ValueError):
            calc_resistance_mm(100, 10, 0, m, self.al, "Default")

    def test_invalid_area(self):
        with self.assertRaises(ValueError):
            calc_resistance_mm(0, 1, 1, self.al, self.al)


class TransientTest(unittest.TestCase):
    def test_matches_analytic_rc_response(self):
        # R=2 K/W, C=50 J/K, P=10 W → T(t) = 25 + 20*(1-exp(-t/100))
        h = solve_transient([1, 50], [25, 25], [0, 10], [25, None], [(0, 1, 2.0)], 0.1, 1000)
        self.assertAlmostEqual(h[-1, 1], 25 + 20 * (1 - math.exp(-1)), delta=0.01)

    def test_reaches_steady_state(self):
        h = solve_transient([1, 5, 5], [0, 0, 0], [0, 0, 3], [20, None, None],
                            [(0, 1, 1.0), (1, 2, 2.0)], 1.0, 2000)
        self.assertAlmostEqual(h[-1, 1], 23.0, places=6)
        self.assertAlmostEqual(h[-1, 2], 29.0, places=6)

    def test_fixed_node_holds_its_temperature_from_start(self):
        h = solve_transient([1, 1], [25, 25], [0, 0], [80, None], [(0, 1, 1.0)], 1.0, 5)
        self.assertTrue((h[:, 0] == 80).all())

    def test_isolated_node_conserves_energy(self):
        h = solve_transient([10], [25], [2], [None], [], 1.0, 10)
        self.assertAlmostEqual(h[-1, 0], 27.0)

    def test_rejects_zero_resistance(self):
        with self.assertRaises(ValueError):
            solve_transient([1, 1], [0, 0], [0, 0], [0, None], [(0, 1, 0.0)], 1.0, 1)

    def test_step_count(self):
        self.assertEqual(step_count(0.3, 0.1), 3)
        for bad in [(0, 1), (1, 0), (1, 10), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                step_count(*bad)



class SteadyTest(unittest.TestCase):
    def test_series_network(self):
        T = solve_steady([0, 0, 3], [20, None, None], [(0, 1, 1.0), (1, 2, 2.0)])
        for actual, expected in zip(T, [20, 23, 29]):
            self.assertAlmostEqual(actual, expected)

    def test_agrees_with_long_transient(self):
        power, fixed = [0, 4, -1, 0], [20, None, None, 60]
        links = [(0, 1, 1.5), (1, 2, 0.7), (2, 3, 3.0), (0, 2, 2.0)]
        h = solve_transient([1, 5, 5, 1], [0] * 4, power, fixed, links, 1.0, 1000)
        for a, b in zip(solve_steady(power, fixed, links), h[-1]):
            self.assertAlmostEqual(a, b, places=6)

    def test_rejects_floating_nodes(self):
        fixed, links = [20, None, None, None], [(0, 1, 1.0), (2, 3, 1.0)]
        self.assertEqual(floating_nodes(fixed, links), [2, 3])
        with self.assertRaises(ValueError):
            solve_steady([0] * 4, fixed, links)


if __name__ == "__main__":
    unittest.main()
