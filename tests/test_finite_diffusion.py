"""Finite-W physics and model/editor agreement, independent of private data."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from core import (ELEMENT_SPECS, ElementType, FitConfig, PREDEFINED_MODELS,
                  WeightSpec, build_circuit_from_netlist, element_impedance,
                  fit_impedance, load_circuit_file, parse_expression_inferred,
                  save_circuit_file)
from core.circuitio import read_circuit_payload


class TestFiniteW(unittest.TestCase):
    def test_finite_limits_and_legacy_parameterization(self):
        f = np.logspace(-12, 10, 90)
        sigma, tau = 200.0, 3.0
        zw = element_impedance(ElementType.WARBURG, f,
                               {"sigma": sigma, "tau_D": tau})
        self.assertAlmostEqual(zw[0].real, sigma * np.sqrt(2 * tau), places=8)
        self.assertLess(abs(zw[0].imag), 1e-7)
        semi = sigma * (1 - 1j) / np.sqrt(2 * np.pi * f)
        np.testing.assert_allclose(zw[-10:], semi[-10:], rtol=1e-12)
        legacy = element_impedance(ElementType.WARBURG_FINITE, f,
                                   {"Y0": 1 / (np.sqrt(2) * sigma),
                                    "B": np.sqrt(tau)})
        np.testing.assert_allclose(zw, legacy, rtol=1e-12, atol=1e-12)

    def test_zero_diffusion_amplitude_is_finite(self):
        f = np.logspace(-8, 8, 25)
        z = element_impedance(ElementType.WARBURG, f,
                              {"sigma": 0.0, "tau_D": 3.0})
        np.testing.assert_array_equal(z, np.zeros_like(z))

    def test_finite_and_semi_prefixes_and_editable_roundtrip(self):
        node = parse_expression_inferred("L1 + W1 + WS1 + WF1")
        types = {e.name: e.type for e in node.iter_elements()}
        self.assertEqual(types["W1"], ElementType.WARBURG)
        self.assertEqual(types["WS1"], ElementType.WARBURG_SEMI_INFINITE)
        self.assertEqual(types["WF1"], ElementType.WARBURG_FINITE)
        self.assertEqual(ELEMENT_SPECS[types["W1"]].params, ("sigma", "tau_D"))
        state = {name: (d, *bounds, False)
                 for name, d, bounds, _ in node.parameter_table()}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "finite.ckt"
            save_circuit_file(path, node, state)
            loaded, loaded_state = load_circuit_file(path)
        f = np.logspace(-5, 6, 50)
        values = {name: values[0] for name, values in loaded_state.items()}
        np.testing.assert_allclose(loaded.impedance(f, values),
                                   node.impedance(f, values), rtol=1e-12)

    def test_diffusion_parameters_can_be_fitted(self):
        f = np.logspace(-3, 3, 90)
        def model(freq, sigma, tau_D):
            return element_impedance(ElementType.WARBURG, freq,
                                      {"sigma": sigma, "tau_D": tau_D})
        measured = model(f, 215.0, 3.2)
        result = fit_impedance(f, measured, model, ["sigma", "tau_D"],
                               [180.0, 1.5], [0.0, 1e-12], [1e9, 1e9],
                               config=FitConfig(weight=WeightSpec("modulus", "data")))
        self.assertTrue(result.success, result.message)
        np.testing.assert_allclose(result.values, [215.0, 3.2], rtol=1e-6)


class TestDefaultCircuitAgreement(unittest.TestCase):
    def test_default_models_have_no_inductor(self):
        for key, count in (("classic", 7), ("extended", 12)):
            model = PREDEFINED_MODELS[key]
            self.assertEqual(len(model.param_names), count)
            node, _ = load_circuit_file(ROOT / "src" / "circuit" / (key + ".ckt"))
            self.assertNotIn(ElementType.INDUCTOR,
                             [e.type for e in node.iter_elements()])
        self.assertIn("Q_c", PREDEFINED_MODELS["extended"].param_names)
        self.assertNotIn("C_gb", PREDEFINED_MODELS["extended"].param_names)

    def test_layout_wiring_and_predefined_model_agree(self):
        path = ROOT / "src" / "circuit" / "extended.ckt"
        node, state = load_circuit_file(path)
        payload = read_circuit_payload(path)
        elements = {e.name: e for e in node.iter_elements()}
        layout = payload["layout"]
        wires = [tuple(wire) for wire in layout["wires"]]
        graphical = build_circuit_from_netlist(elements, wires,
                                               list(layout["ports"]))
        self.assertEqual(set(layout["elements"]), set(elements))
        f = np.logspace(-5, 8, 121)
        values = {name: item[0] for name, item in state.items()}
        z = node.impedance(f, values)
        np.testing.assert_allclose(graphical.impedance(f, values), z, rtol=1e-12)
        model = PREDEFINED_MODELS["extended"]
        np.testing.assert_allclose(model.func(f, *model.defaults), z, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
