import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lptn_core import (STEFAN_BOLTZMANN, Material, PowerProfile, calc_resistance_mm,
                       convection_resistance, floating_nodes, parse_power_csv,
                       radiation_coefficient, radiation_heat_flow, solve_steady,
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



class ConvectionRadiationTest(unittest.TestCase):
    def test_convection_resistance(self):
        self.assertAlmostEqual(convection_resistance(10000, 10), 10.0)   # 1/(10 * 0.01)
        with self.assertRaises(ValueError):
            convection_resistance(100, 0)

    def test_steady_radiation_matches_analytic(self):
        # 20W を 0.01m², ε=0.8 だけで 25°C に放熱: T⁴ = T0⁴ + P/(εσA)
        k = radiation_coefficient(10000, 0.8)
        expected = (298.15**4 + 20 / (0.8 * STEFAN_BOLTZMANN * 0.01))**0.25 - 273.15
        T = solve_steady([0, 20], [25, None], [], [(0, 1, k)])
        self.assertAlmostEqual(T[1], expected, places=6)

    def test_transient_cooling_matches_analytic(self):
        # 絶対零度への放射冷却: T⁻³ = T0⁻³ + 3(εσA/C)t
        k = radiation_coefficient(1e6, 1.0)
        h = solve_transient([1000, 1000], [0, 226.85], [0, 0], [-273.15, None], [], 0.05, 4000, [(0, 1, k)])
        expected = (500**-3 + 3 * k / 1000 * 200)**(-1 / 3) - 273.15
        self.assertAlmostEqual(h[-1, 1], expected, delta=0.05)

    def test_mixed_network_balances_and_agrees_with_transient(self):
        power, fixed = [0, 30, 5], [20, None, None]
        links, rad = [(0, 1, 5.0), (1, 2, 2.0)], [(0, 2, 1e-9), (0, 1, 3e-10)]
        T = solve_steady(power, fixed, links, rad)
        out = ((T[1] - T[0]) / 5 + radiation_heat_flow(1e-9, T[2], T[0])
               + radiation_heat_flow(3e-10, T[1], T[0]))
        self.assertAlmostEqual(out, 35, places=6)
        h = solve_transient([1, 20, 20], [20] * 3, power, fixed, links, 5.0, 1000, rad)
        for a, b in zip(T, h[-1]):
            self.assertAlmostEqual(a, b, places=5)

    def test_random_networks_converge(self):
        import random
        rng = random.Random(0)
        for _ in range(200):
            n = rng.randint(2, 8)
            links, rad = [], []
            for i in range(1, n):
                j = rng.randrange(i)
                if rng.random() < 0.5: links.append((i, j, 10**rng.uniform(-2, 3)))
                else: rad.append((i, j, 10**rng.uniform(-11, -8)))
            power = [0] + [10**rng.uniform(-2, 1.5) for _ in range(1, n)]
            T = solve_steady(power, [25] + [None] * (n - 1), links, rad)
            into = (sum((T[a] - T[b]) / r for a, b, r in links if b == 0)
                    + sum(radiation_heat_flow(k, T[a], T[b]) for a, b, k in rad if b == 0))
            self.assertAlmostEqual(into / sum(power), 1, places=5)

    def test_rejects_impossible_cooling(self):
        with self.assertRaises(ValueError):
            solve_steady([0, -1e6], [25, None], [], [(0, 1, 1e-9)])


class PowerProfileTest(unittest.TestCase):
    def test_on_off_keeps_energy_even_with_coarse_steps(self):
        p = PowerProfile("OnOff", power=10, period=10, on_time=3)
        self.assertEqual([round(v, 9) for v in p.averages([0, 1, 2, 3, 4, 10, 11])], [10, 10, 10, 0, 0, 10])
        self.assertAlmostEqual(sum(p.averages(range(0, 71, 7))) * 7, 210)
        self.assertAlmostEqual(p.mean(), 3)

    def test_table_interpolates_steps_and_holds_ends(self):
        p = PowerProfile("Table", table=[[1, 0], [3, 4], [3, 10], [5, 10]])
        got = p.averages([0, 1, 2, 3, 4, 6])
        for a, b in zip(got, [0, 1, 3, 10, 10]):
            self.assertAlmostEqual(a, b)
        self.assertAlmostEqual(p.mean(), (4 + 20) / 4)

    def test_time_varying_power_heats_isolated_node(self):
        p = PowerProfile("OnOff", power=10, period=4, on_time=2).averages(range(9))
        h = solve_transient([10], [0], p.reshape(-1, 1), [None], [], 1.0, 8)
        self.assertAlmostEqual(h[2, 0], 2)
        self.assertAlmostEqual(h[4, 0], 2)
        self.assertAlmostEqual(h[8, 0], 4)

    def test_csv(self):
        self.assertEqual(parse_power_csv("time,power\n0,1\n\n5,2.5\n"), [[0, 1], [5, 2.5]])
        for bad in ["", "t,P\n", "0,1\nx,2\n", "5,1\n0,1\n", "0\n1\n", "0,nan\n"]:
            with self.assertRaises(ValueError):
                parse_power_csv(bad)

    def test_invalid_on_off(self):
        for period, on_time in [(0, 0), (10, 11), (10, -1)]:
            with self.assertRaises(ValueError):
                PowerProfile("OnOff", 1, period, on_time)


if __name__ == "__main__":
    unittest.main()
