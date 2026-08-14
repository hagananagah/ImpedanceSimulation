"""Unit and regression tests for the core package.

Run with the project environment:

    python -m unittest discover -s tests -v

The regression tests fit ``dataset/4 13'43 1.3D(1).txt`` and compare against
``dataset/res.txt`` (produced by the legacy tool with Data-Modulus weighting
and initial values at the reported parameters).
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (CircuitElement, CircuitNode, Connection, ElementType,
                  FitConfig, PREDEFINED_MODELS, WeightSpec, element_impedance,
                  fit_impedance, goodness_of_fit, load_circuit_file,
                  load_impedance_data, save_circuit_file, save_fit_curve,
                  parallel)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = next((PROJECT_ROOT / "dataset").glob("*.txt"))
DATA_FILE = [p for p in (PROJECT_ROOT / "dataset").glob("*.txt")
             if p.name != "res.txt"][0]

# Reference values from dataset/res.txt (legacy tool output).
REF_PARAMS = {
    "R_s": (3.1201e+01, 1.9203e+00),
    "R_ct": (3.5949e+02, 9.0013e+00),
    "C_g": (2.2608e-08, 4.1232e-09),
    "n_g": (9.3709e-01, 9.1827e-03),
    "R_rec": (1.0171e+03, 6.7665e+01),
    "C_mu": (4.1447e-05, 8.1681e-06),
    "n_mu": (7.9127e-01, 3.9483e-02),
}
REF_SSR = 2.1838e+04
REF_RMSE = 1.2489e+01
REF_REL = 0.12316153
REF_N = 70


class TestElements(unittest.TestCase):
    def setUp(self):
        self.f = np.array([100.0, 1e4])
        self.w = 2 * np.pi * self.f

    def test_resistor(self):
        Z = element_impedance(ElementType.RESISTOR, self.f, {"R": 50.0})
        np.testing.assert_allclose(Z, 50.0 + 0j)

    def test_capacitor(self):
        Z = element_impedance(ElementType.CAPACITOR, self.f, {"C": 1e-6})
        np.testing.assert_allclose(Z, 1.0 / (1j * self.w * 1e-6))

    def test_inductor(self):
        Z = element_impedance(ElementType.INDUCTOR, self.f, {"L": 1e-3})
        np.testing.assert_allclose(Z, 1j * self.w * 1e-3)

    def test_cpe_n1_is_capacitor(self):
        # CPE with n=1 must equal an ideal capacitor with C=Q.
        Z_cpe = element_impedance(ElementType.CPE, self.f, {"Q": 2e-6, "n": 1.0})
        Z_c = element_impedance(ElementType.CAPACITOR, self.f, {"C": 2e-6})
        np.testing.assert_allclose(Z_cpe, Z_c, rtol=1e-12)

    def test_cpe_phase(self):
        # CPE phase angle is -n*90 deg.
        Z = element_impedance(ElementType.CPE, self.f, {"Q": 1e-5, "n": 0.8})
        np.testing.assert_allclose(np.angle(Z, deg=True), -72.0, rtol=1e-12)

    def test_warburg_phase(self):
        # Semi-infinite Warburg: constant -45 deg phase.
        Z = element_impedance(ElementType.WARBURG, self.f, {"sigma": 10.0})
        np.testing.assert_allclose(np.angle(Z, deg=True), -45.0, rtol=1e-12)
        np.testing.assert_allclose(np.abs(Z), 10.0 * np.sqrt(2.0 / self.w),
                                   rtol=1e-12)

    def test_warburg_finite_low_freq_limit(self):
        # tanh(x)/x -> 1 for small x: Z -> B/Y0 (purely resistive).
        Z = element_impedance(ElementType.WARBURG_FINITE, np.array([1e-8]),
                              {"Y0": 1e-3, "B": 1e-3})
        self.assertAlmostEqual(Z[0].real, 1.0, places=6)
        self.assertAlmostEqual(Z[0].imag, 0.0, places=6)

    def test_rejects_nonpositive_frequency(self):
        with self.assertRaises(ValueError):
            element_impedance(ElementType.RESISTOR, np.array([0.0]), {"R": 1.0})
        with self.assertRaises(ValueError):
            element_impedance(ElementType.CAPACITOR, np.array([-3.0]),
                              {"C": 1e-6})


class TestCircuit(unittest.TestCase):
    def test_series_parallel(self):
        f = np.array([1e3])
        w = 2 * np.pi * f
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        sub = CircuitNode()
        sub.add(CircuitElement(ElementType.RESISTOR, "R2"))
        sub.add(CircuitElement(ElementType.CAPACITOR, "C1"), Connection.PARALLEL)
        root.add(sub, Connection.SERIES)

        params = {"R1_R": 10.0, "R2_R": 100.0, "C1_C": 1e-6}
        Z = root.impedance(f, params)
        Z_ref = 10.0 + parallel(100.0 + 0j, 1.0 / (1j * w * 1e-6))
        np.testing.assert_allclose(Z, Z_ref, rtol=1e-12)

    def test_connection_count_validated(self):
        node = CircuitNode()
        node.add(CircuitElement(ElementType.RESISTOR, "R1"))
        node.add(CircuitElement(ElementType.RESISTOR, "R2"), Connection.SERIES)
        node.connections.append(Connection.SERIES)  # corrupt on purpose
        with self.assertRaises(ValueError):
            node.impedance(np.array([1.0]), {})

    def test_empty_circuit_is_zero(self):
        Z = CircuitNode().impedance(np.array([1.0, 2.0]), {})
        np.testing.assert_array_equal(Z, [0j, 0j])

    def test_to_string(self):
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        sub = CircuitNode()
        sub.add(CircuitElement(ElementType.CAPACITOR, "C1"))
        sub.add(CircuitElement(ElementType.RESISTOR, "R2"), Connection.PARALLEL)
        root.add(sub, Connection.SERIES)
        self.assertEqual(root.to_string(), "R1 - (C1 || R2)")

    def test_json_file_round_trip(self):
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        sub = CircuitNode()
        sub.add(CircuitElement(ElementType.CPE, "Q1"))
        sub.add(CircuitElement(ElementType.RESISTOR, "R2"), Connection.PARALLEL)
        root.add(sub, Connection.SERIES)
        state = {"R1_R": (25.0, 0.0, 1e3, True),
                 "Q1_Q": (1e-6, 1e-20, 0.1, False)}

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "circuit.json"
            save_circuit_file(path, root, state)
            node2, state2 = load_circuit_file(path)
            # raw JSON must be the documented format
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["format"], "impedance-circuit")

        self.assertEqual(node2.to_string(), "R1 - (Q1 || R2)")
        self.assertEqual(state2["R1_R"], (25.0, 0.0, 1e3, True))
        self.assertEqual(state2["Q1_Q"], (1e-6, 1e-20, 0.1, False))
        # missing entries fall back to defaults
        self.assertEqual(state2["Q1_n"][0], 0.8)

        f = np.logspace(0, 5, 11)
        params = {k: v[0] for k, v in state2.items()}
        np.testing.assert_allclose(root.impedance(f, params),
                                   node2.impedance(f, params), rtol=1e-12)


class TestDataIO(unittest.TestCase):
    def test_load_dataset(self):
        freq, Z = load_impedance_data(DATA_FILE)
        self.assertEqual(freq.size, REF_N)
        self.assertTrue(np.all(freq > 0))
        self.assertAlmostEqual(freq[0], 6.816e5, places=4)
        self.assertAlmostEqual(Z[0].real, 3.046e1, places=4)
        self.assertAlmostEqual(Z[0].imag, -4.259e0, places=4)

    def test_3col_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "d.txt"
            path.write_text("freq re im\n1.0 10.0 -5.0\n2.0 11.0 -6.0\n",
                            encoding="utf-8")
            freq, Z = load_impedance_data(path)
            np.testing.assert_allclose(freq, [1.0, 2.0])
            np.testing.assert_allclose(Z.imag, [-5.0, -6.0])

    def test_rejects_bad_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "d.txt"
            path.write_text("no data here\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_impedance_data(path)

    def test_save_fit_curve(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "curve.txt"
            save_fit_curve(path, np.array([1.0]), np.array([3 + 4j]))
            freq, Z = load_impedance_data(path)
            np.testing.assert_allclose(freq, [1.0])
            np.testing.assert_allclose(Z, [3 + 4j])


class TestFitting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freq, cls.Z = load_impedance_data(DATA_FILE)
        cls.model = PREDEFINED_MODELS["classic"]

    def _fit(self, p0, **kwargs):
        cfg = FitConfig(method="trf", max_nfev=10000,
                        weight=WeightSpec("modulus", "data"))
        return fit_impedance(self.freq, self.Z, self.model.func,
                             self.model.param_names, p0,
                             [b[0] for b in self.model.bounds],
                             [b[1] for b in self.model.bounds],
                             config=cfg, **kwargs)

    def test_reproduces_reference_fit(self):
        """Starting from the reference values, the fit must converge to the
        dataset/res.txt results (values, uncertainties, metrics)."""
        p0 = [REF_PARAMS[n][0] for n in self.model.param_names]
        res = self._fit(p0)
        self.assertTrue(res.success)
        for i, name in enumerate(res.param_names):
            exp_val, exp_err = REF_PARAMS[name]
            self.assertAlmostEqual(res.values[i], exp_val,
                                   delta=abs(exp_val) * 1e-3,
                                   msg=f"value of {name}")
            self.assertAlmostEqual(res.stderr[i], exp_err,
                                   delta=exp_err * 1e-3,
                                   msg=f"stderr of {name}")
        self.assertAlmostEqual(res.metrics["SSR"], REF_SSR,
                               delta=REF_SSR * 1e-3)
        self.assertAlmostEqual(res.metrics["RMSE"], REF_RMSE,
                               delta=REF_RMSE * 1e-3)
        self.assertAlmostEqual(res.metrics["Relative RMSE"], REF_REL,
                               delta=REF_REL * 1e-3)
        self.assertEqual(res.metrics["Data points"], REF_N)

    def test_fixed_parameters(self):
        p0 = [REF_PARAMS[n][0] for n in self.model.param_names]
        fixed = [name == "R_s" for name in self.model.param_names]
        res = self._fit(p0, fixed=fixed)
        i = res.param_names.index("R_s")
        self.assertEqual(res.values[i], p0[i])
        self.assertEqual(res.stderr[i], 0.0)
        self.assertEqual(res.free_indices,
                         [k for k in range(7) if k != i])

    def test_all_fixed_raises(self):
        with self.assertRaises(ValueError):
            self._fit([10.0] * 7, fixed=[True] * 7)

    def test_metrics_unweighted_by_default(self):
        # goodness_of_fit must not depend on the fit weighting
        Z_fit = self.Z * 1.01
        m = goodness_of_fit(self.Z, Z_fit)
        resid2 = (self.Z.real - Z_fit.real) ** 2 + (self.Z.imag - Z_fit.imag) ** 2
        self.assertAlmostEqual(m["SSR"], float(np.sum(resid2)))
        self.assertIsNone(m["WSSR"])

    def test_predefined_classic_matches_circuit(self):
        """The predefined classic model and the equivalent custom circuit
        must evaluate identically."""
        from core import load_circuit_file
        node, state = load_circuit_file(PROJECT_ROOT / "examples"
                                        / "classic_equivalent.json")
        params = {k: v[0] for k, v in state.items()}
        vals = [REF_PARAMS[n][0] for n in self.model.param_names]
        np.testing.assert_allclose(
            node.impedance(self.freq, params),
            self.model.func(self.freq, *vals), rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
