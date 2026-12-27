"""Unit and regression tests for the core package.

Run with the project environment from the project root:

    python -m unittest discover -s tests -v

The regression tests fit ``dataset/4 13'43 1.3D(1).txt`` and compare against
``dataset/res.txt`` (produced by the legacy tool with Data-Modulus weighting
and initial values at the reported parameters).
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from core import (CircuitElement, CircuitNode, Connection, ElementType,
                  FitConfig, PREDEFINED_MODELS, WeightSpec, circuit_to_expression,
                  element_impedance, fit_impedance, goodness_of_fit,
                  load_circuit_file, load_impedance_data, parallel,
                  parse_circuit_expression, parse_expression_inferred,
                  read_result_file, render_circuit,
                  save_circuit_file, save_fit_curve, write_result_file,
                  CircuitFileError)
from core.circuitio import DEFAULT_CIRCUIT_DIR

DATA_FILE = next((p for p in (PROJECT_ROOT / "dataset").glob("*.txt")
                  if p.name != "res.txt"), None)

# Reference values from dataset/res.txt (legacy tool output).
REF_PARAMS = {
    "R_s": (3.1201e+01, 1.9203e+00),
    "R_ct": (3.5949e+02, 9.0013e+00),
    "Q_g": (2.2608e-08, 4.1232e-09),
    "n_g": (9.3709e-01, 9.1827e-03),
    "R_rec": (1.0171e+03, 6.7665e+01),
    "Q_mu": (4.1447e-05, 8.1681e-06),
    "n_mu": (7.9127e-01, 3.9483e-02),
}
REF_SSR = 2.1838e+04
REF_RMSE = 1.2489e+01
REF_REL = 0.12316153
REF_N = 70

TMP = PROJECT_ROOT / "tmp" / "test_out"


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
        Z = element_impedance(ElementType.WARBURG_SEMI_INFINITE, self.f,
                              {"sigma": 10.0})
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


class TestPredefinedModels(unittest.TestCase):
    def test_extended_topology(self):
        f = np.array([1.0, 1e3, 1e6])
        omega = 2.0 * np.pi * f
        values = (7.0, 31.0, 2.3e-6, 0.91, 173.0, 7.1e-5, 0.76,
                  509.0, 4.7e-7, 0.83, 200.0, 3.0)

        (R_s, R_ct, Q_g, n_g, R_rec, Q_mu, n_mu,
         R_c, Q_c, n_c, sigma_W, tau_D) = values
        z = np.sqrt(1j * omega * tau_D)
        exp_minus_2z = np.exp(-2 * z)
        tanh_z = (1 - exp_minus_2z) / (1 + exp_minus_2z)
        Z_W = sigma_W * np.sqrt(2 * tau_D) * tanh_z / z
        Z_Qg = 1.0 / (Q_g * (1j * omega) ** n_g)
        Z_Qmu = 1.0 / (Q_mu * (1j * omega) ** n_mu)
        Z_Qc = 1.0 / (Q_c * (1j * omega) ** n_c)
        expected = Z_W + R_s + parallel(
            Z_Qg,
            R_ct + parallel(Z_Qmu, R_rec + parallel(R_c, Z_Qc)),
        )

        actual = PREDEFINED_MODELS["extended"].func(f, *values)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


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
        self.assertEqual(root.to_string(), "R1 + (C1 || R2)")

    def test_netlist_reduction(self):
        """Wire netlist -> series/parallel tree (as the graphical editor)."""
        from core import (build_circuit_from_netlist, element_terminal,
                          port_terminal)
        elements = {"R1": CircuitElement(ElementType.RESISTOR, "R1"),
                    "R2": CircuitElement(ElementType.RESISTOR, "R2"),
                    "C1": CircuitElement(ElementType.CAPACITOR, "C1")}
        wires = [
            (port_terminal("P1"), element_terminal("R1", "left")),
            (element_terminal("R1", "right"), element_terminal("R2", "left")),
            (element_terminal("R2", "left"), element_terminal("C1", "left")),
            (element_terminal("R1", "right"), element_terminal("C1", "left")),
            (element_terminal("R2", "right"), element_terminal("C1", "right")),
            (element_terminal("R2", "right"), port_terminal("P2")),
        ]
        node = build_circuit_from_netlist(elements, wires, ["P1", "P2"])
        f = np.array([1e3])
        w = 2 * np.pi * f
        Z = node.impedance(f, {"R1_R": 10.0, "R2_R": 100.0, "C1_C": 1e-6})
        Z_ref = 10.0 + parallel(100.0 + 0j, 1.0 / (1j * w * 1e-6))
        np.testing.assert_allclose(Z, Z_ref, rtol=1e-12)

    def test_netlist_requires_two_ports(self):
        from core import build_circuit_from_netlist
        elements = {"R1": CircuitElement(ElementType.RESISTOR, "R1")}
        with self.assertRaises(ValueError):
            build_circuit_from_netlist(elements, [], ["P1"])


class TestWiringRoundtrip(unittest.TestCase):
    """core.netlist.wires_for_circuit: tree -> wires -> tree must preserve
    the impedance (used by the graphical editor's auto-wiring)."""

    def _roundtrip(self, node):
        from core import (build_circuit_from_netlist, wires_for_circuit)
        wires = wires_for_circuit(node)
        elements = {e.name: CircuitElement(e.type, e.name)
                    for e in node.iter_elements()}
        rebuilt = build_circuit_from_netlist(elements, wires,
                                             ["PORT1", "PORT2"])
        f = np.logspace(0, 6, 25)
        params = {}
        for name, default, _bounds, _unit in node.parameter_table():
            params[name] = default
        np.testing.assert_allclose(rebuilt.impedance(f, params),
                                   node.impedance(f, params),
                                   rtol=1e-10, atol=1e-12)

    def test_series_parallel_nesting(self):
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        sub = CircuitNode()
        sub.add(CircuitElement(ElementType.RESISTOR, "R2"))
        sub.add(CircuitElement(ElementType.CPE, "Q1"), Connection.PARALLEL)
        root.add(sub, Connection.SERIES)
        sub2 = CircuitNode()
        sub2.add(CircuitElement(ElementType.RESISTOR, "R3"))
        sub2.add(CircuitElement(ElementType.CPE, "Q2"), Connection.PARALLEL)
        root.add(sub2, Connection.SERIES)
        self._roundtrip(root)

    def test_mixed_connections_in_one_group(self):
        """Flat node R1 + R2 || R3 evaluates as (R1 + R2) || R3."""
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        root.add(CircuitElement(ElementType.RESISTOR, "R2"),
                 Connection.SERIES)
        root.add(CircuitElement(ElementType.CAPACITOR, "C1"),
                 Connection.PARALLEL)
        self._roundtrip(root)

    def test_deeply_nested(self):
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        outer = CircuitNode()
        outer.add(CircuitElement(ElementType.RESISTOR, "R2"))
        inner = CircuitNode()
        inner.add(CircuitElement(ElementType.RESISTOR, "R3"))
        inner.add(CircuitElement(ElementType.CAPACITOR, "C1"),
                  Connection.SERIES)
        outer.add(inner, Connection.PARALLEL)
        root.add(outer, Connection.SERIES)
        self._roundtrip(root)

    def test_single_element(self):
        root = CircuitNode()
        root.add(CircuitElement(ElementType.RESISTOR, "R1"))
        self._roundtrip(root)

    def test_simplified_flattens_wrappers(self):
        """Netlist-style wrapper nodes flatten: impedance unchanged."""
        par = CircuitNode()
        par.add(CircuitElement(ElementType.RESISTOR, "R3"))
        par.add(CircuitElement(ElementType.CAPACITOR, "C1"),
                Connection.PARALLEL)
        wrap_par = CircuitNode()
        wrap_par.add(par)
        r2 = CircuitNode()
        r2.add(CircuitElement(ElementType.RESISTOR, "R2"))
        series2 = CircuitNode()
        series2.add(r2)
        series2.add(wrap_par, Connection.SERIES)
        wrap_series2 = CircuitNode()
        wrap_series2.add(series2)
        r1 = CircuitNode()
        r1.add(CircuitElement(ElementType.RESISTOR, "R1"))
        wrap_r1 = CircuitNode()
        wrap_r1.add(r1)
        root = CircuitNode()
        root.add(wrap_r1)
        root.add(wrap_series2, Connection.SERIES)

        flat = root.simplified()
        self.assertEqual(flat.to_string(), "R1 + R2 + (R3 || C1)")
        f = np.logspace(0, 6, 11)
        params = {n: d for n, d, _b, _u in root.parameter_table()}
        np.testing.assert_allclose(flat.impedance(f, params),
                                   root.impedance(f, params), rtol=1e-12)

    def test_simplified_keeps_mixed_groups(self):
        """A parallel group inside a series chain must survive."""
        par = CircuitNode()
        par.add(CircuitElement(ElementType.RESISTOR, "R1"))
        par.add(CircuitElement(ElementType.RESISTOR, "R2"),
                Connection.PARALLEL)
        root = CircuitNode()
        root.add(par)
        root.add(CircuitElement(ElementType.CAPACITOR, "C1"),
                 Connection.SERIES)
        flat = root.simplified()
        self.assertEqual(flat.to_string(), "(R1 || R2) + C1")

    def test_default_circuit_files(self):
        for name in ("classic.ckt", "extended.ckt"):
            node, _state = load_circuit_file(DEFAULT_CIRCUIT_DIR / name)
            self._roundtrip(node)


class TestCircuitFile(unittest.TestCase):
    """The human-editable .ckt template format."""

    def setUp(self):
        TMP.mkdir(parents=True, exist_ok=True)

    def test_expression_precedence(self):
        # parallel binds tighter than series: "R1 + C1 || R2" = R1 + (C1||R2)
        types = {"R1": ElementType.RESISTOR, "C1": ElementType.CAPACITOR,
                 "R2": ElementType.RESISTOR}
        node = parse_circuit_expression("R1 + C1 || R2", types)
        f = np.array([1e3])
        w = 2 * np.pi * f
        Z = node.impedance(f, {"R1_R": 10.0, "C1_C": 1e-6, "R2_R": 100.0})
        Z_ref = 10.0 + parallel(1.0 / (1j * w * 1e-6), 100.0 + 0j)
        np.testing.assert_allclose(Z, Z_ref, rtol=1e-12)

    def test_expression_errors(self):
        types = {"R1": ElementType.RESISTOR, "C1": ElementType.CAPACITOR}
        with self.assertRaises(CircuitFileError):  # undeclared element
            parse_circuit_expression("R1 + R9", types)
        with self.assertRaises(CircuitFileError):  # unused declaration
            parse_circuit_expression("R1", types)
        with self.assertRaises(CircuitFileError):  # used twice
            parse_circuit_expression("R1 || R1 + C1", types)
        with self.assertRaises(CircuitFileError):  # syntax error
            parse_circuit_expression("R1 +", types)
        with self.assertRaises(CircuitFileError):  # unbalanced parens
            parse_circuit_expression("(R1 + C1", types)

    def test_round_trip(self):
        types = {"R1": ElementType.RESISTOR, "Q1": ElementType.CPE,
                 "R2": ElementType.RESISTOR}
        node = parse_circuit_expression("R1 + (Q1 || R2)", types)
        state = {"R1_R": (25.0, 0.0, 1e3, True), "Q1_Q": (1e-6, 1e-20, 0.1, False)}
        path = TMP / "roundtrip.ckt"
        save_circuit_file(path, node, state, name="test circuit",
                          description="round trip")
        text = path.read_text(encoding="utf-8")
        self.assertIn("R1 + (Q1 || R2)", text)
        node2, state2 = load_circuit_file(path)
        self.assertEqual(circuit_to_expression(node2), "R1 + (Q1 || R2)")
        self.assertEqual(state2["R1_R"], (25.0, 0.0, 1e3, True))
        self.assertEqual(state2["Q1_Q"], (1e-6, 1e-20, 0.1, False))
        self.assertEqual(state2["Q1_n"][0], 0.8)  # default for omitted param

        f = np.logspace(0, 5, 11)
        params = {k: v[0] for k, v in state2.items()}
        np.testing.assert_allclose(node.impedance(f, params),
                                   node2.impedance(f, params), rtol=1e-12)

    def test_shorthand_parameter_value(self):
        path = TMP / "shorthand.ckt"
        path.write_text(
            "elements:\n  R1: R\n  C1: C\n"
            "circuit: \"R1 + C1\"\n"
            "parameters:\n  R1_R: 42\n",
            encoding="utf-8")
        node, state = load_circuit_file(path)
        self.assertEqual(state["R1_R"][0], 42.0)
        self.assertEqual(state["C1_C"][0], 1e-6)  # element default

    def test_bundled_default_circuits(self):
        """src/circuit/classic.ckt and extended.ckt must match the
        predefined models at the default parameter values."""
        f = np.logspace(0, 6, 25)
        for name in ("classic", "extended"):
            node, state = load_circuit_file(DEFAULT_CIRCUIT_DIR / f"{name}.ckt")
            params = {k: v[0] for k, v in state.items()}
            model = PREDEFINED_MODELS[name]
            np.testing.assert_allclose(
                node.impedance(f, params),
                model.func(f, *model.defaults), rtol=1e-10)

    def test_render_circuit(self):
        node, _ = load_circuit_file(DEFAULT_CIRCUIT_DIR / "classic.ckt")
        art = render_circuit(node)
        for name in ("[Rs]", "[Rct]", "[Qg]", "[Rrec]", "[Qmu]"):
            self.assertIn(name, art)
        lines = art.splitlines()
        self.assertGreaterEqual(len(lines), 3)
        self.assertTrue(all(len(line) == len(lines[0]) for line in lines))


class TestDataIO(unittest.TestCase):
    def setUp(self):
        TMP.mkdir(parents=True, exist_ok=True)

    @unittest.skipIf(DATA_FILE is None, "Optional legacy dataset is absent")
    def test_load_dataset(self):
        freq, Z = load_impedance_data(DATA_FILE)
        self.assertEqual(freq.size, REF_N)
        self.assertTrue(np.all(freq > 0))
        self.assertAlmostEqual(freq[0], 6.816e5, places=4)
        self.assertAlmostEqual(Z[0].real, 3.046e1, places=4)
        self.assertAlmostEqual(Z[0].imag, -4.259e0, places=4)

    def test_3col_file(self):
        path = TMP / "d3.txt"
        path.write_text("freq re im\n1.0 10.0 -5.0\n2.0 11.0 -6.0\n",
                        encoding="utf-8")
        freq, Z = load_impedance_data(path)
        np.testing.assert_allclose(freq, [1.0, 2.0])
        np.testing.assert_allclose(Z.imag, [-5.0, -6.0])

    def test_rejects_bad_file(self):
        path = TMP / "bad.txt"
        path.write_text("no data here\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_impedance_data(path)

    def test_save_fit_curve(self):
        path = TMP / "curve.txt"
        save_fit_curve(path, np.array([1.0]), np.array([3 + 4j]))
        freq, Z = load_impedance_data(path)
        np.testing.assert_allclose(freq, [1.0])
        np.testing.assert_allclose(Z, [3 + 4j])


@unittest.skipIf(DATA_FILE is None, "Optional legacy fit dataset is absent")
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
        """The predefined classic model and the bundled classic.ckt must
        evaluate identically (checked at the reference parameters)."""
        node, state = load_circuit_file(DEFAULT_CIRCUIT_DIR / "classic.ckt")
        rename = {"Rs_R": "R_s", "Rct_R": "R_ct", "Qg_Q": "Q_g",
                  "Qg_n": "n_g", "Rrec_R": "R_rec", "Qmu_Q": "Q_mu",
                  "Qmu_n": "n_mu"}
        params = {}
        for key, ref_name in rename.items():
            params[key] = REF_PARAMS[ref_name][0]
        vals = [REF_PARAMS[n][0] for n in self.model.param_names]
        np.testing.assert_allclose(
            node.impedance(self.freq, params),
            self.model.func(self.freq, *vals), rtol=1e-10)

    def test_result_file_round_trip(self):
        p0 = [REF_PARAMS[n][0] for n in self.model.param_names]
        res = self._fit(p0)
        TMP.mkdir(parents=True, exist_ok=True)
        path = TMP / "result.yaml"
        write_result_file(path, res, list(self.model.units),
                          data_file=str(DATA_FILE), model="classic",
                          weighting="data-modulus", method="trf")
        payload = read_result_file(path)
        self.assertEqual(payload["format"], "impedance-fit-result")
        self.assertEqual(payload["model"], "classic")
        self.assertTrue(payload["converged"])
        self.assertAlmostEqual(payload["parameters"]["R_s"]["value"],
                               REF_PARAMS["R_s"][0], delta=0.1)
        self.assertAlmostEqual(payload["metrics"]["SSR"], REF_SSR,
                               delta=REF_SSR * 1e-3)
        # file must be plain human-readable YAML
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(raw["parameters"]["n_mu"]["unit"] if "unit" in
                         raw["parameters"]["n_mu"] else "", "")


class TestParseExpressionInferred(unittest.TestCase):
    """Type inference for the interactive text editor (no elements section)."""

    def test_infers_types_from_prefix(self):
        node = parse_expression_inferred("R1 + (C2 || Q3)")
        types = {e.name: e.type for e in node.iter_elements()}
        self.assertEqual(types, {"R1": ElementType.RESISTOR,
                                 "C2": ElementType.CAPACITOR,
                                 "Q3": ElementType.CPE})
        self.assertEqual(circuit_to_expression(node), "R1 + (C2 || Q3)")

    def test_wf_prefix_beats_w(self):
        node = parse_expression_inferred("WF1 + W1")
        types = {e.name: e.type for e in node.iter_elements()}
        self.assertEqual(types["WF1"], ElementType.WARBURG_FINITE)
        self.assertEqual(types["W1"], ElementType.WARBURG)

    def test_all_type_letters(self):
        node = parse_expression_inferred("R1 + C1 + L1 + Q1 + W1 + WF1 + WS1")
        self.assertEqual(len(list(node.iter_elements())), 7)

    def test_unknown_prefix_rejected(self):
        with self.assertRaises(CircuitFileError):
            parse_expression_inferred("foo + R1")

    def test_duplicate_name_rejected(self):
        with self.assertRaises(CircuitFileError):
            parse_expression_inferred("R1 + R1")

    def test_syntax_error_rejected(self):
        with self.assertRaises(CircuitFileError):
            parse_expression_inferred("R1 + (Q1 ||")

    def test_single_pipe_is_parallel(self):
        node = parse_expression_inferred("R1 | Q1")
        self.assertEqual(circuit_to_expression(node), "R1 || Q1")


if __name__ == "__main__":
    unittest.main()
