"""Predefined equivalent-circuit models.

Model functions take ``f`` (Hz, array-like) as first argument followed by the
model parameters as floats, and return the complex impedance array.

Models
------
classic  : R_s + (R_ct || CPE_g) + (R_rec || CPE_mu)
           Typical three-contribution spectrum: series resistance, a
           high-frequency charge-transfer arc and a low-frequency
           recombination arc (common for e.g. perovskite solar cells).
extended : nested local-polarization model with finite tanh diffusion:
           W + R_s + (CPE_g || (R_ct +
           (CPE_mu || (R_rec + (R_c || CPE_c)))))

Neither default model includes an inductor.  L remains available as a
separate element for custom circuits.  All Q parameters below are CPE
coefficients, not ideal capacitances unless their exponent is one.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from .elements import (finite_tanh_impedance, finite_tanh_y0_b_impedance,
                       parallel, require_positive_frequency)


def _z_cpe(omega: np.ndarray, Q: float, n: float) -> np.ndarray:
    """CPE impedance: Z = 1 / (Q * (j*omega)^n)."""
    return 1.0 / (Q * (1j * omega) ** n)


def model_classic(f, R_s, R_ct, Q_g, n_g, R_rec, Q_mu, n_mu):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    omega = 2.0 * np.pi * f
    Z_ct = parallel(R_ct, _z_cpe(omega, Q_g, n_g))
    Z_rec = parallel(R_rec, _z_cpe(omega, Q_mu, n_mu))
    return R_s + Z_ct + Z_rec


def model_extended(f, R_s, R_ct, Q_g, n_g, R_rec, Q_mu, n_mu,
                   R_c, Q_c, n_c, sigma_W, tau_D):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    omega = 2.0 * np.pi * f
    Z_W = finite_tanh_impedance(omega, sigma_W, tau_D)
    Z_c = parallel(R_c, _z_cpe(omega, Q_c, n_c))
    Z_rec_path = R_rec + Z_c
    Z_mu = parallel(_z_cpe(omega, Q_mu, n_mu), Z_rec_path)
    Z_ct_path = R_ct + Z_mu
    Z_nested = parallel(_z_cpe(omega, Q_g, n_g), Z_ct_path)
    return Z_W + R_s + Z_nested


@dataclass(frozen=True)
class PredefinedModel:
    key: str                  # short key used by the CLI (e.g. "classic")
    label: str                # human-readable label used by the GUI
    func: Callable
    param_names: Tuple[str, ...]
    units: Tuple[str, ...]
    defaults: Tuple[float, ...]
    bounds: Tuple[Tuple[float, float], ...]


_R = (10.0, (0.0, 1e15), "Ohm")
_Q = (1e-6, (1e-20, 0.1), "F*s^(n-1)")
_N = (0.8, (0.5, 1.0), "")
_SIGMA = (200.0, (0.0, 1e9), "Ohm*s^(-1/2)")
_TAU_D = (3.0, (1e-12, 1e9), "s")


def _pack(specs):
    names, defaults, bounds, units = [], [], [], []
    for pname, (default, bound, unit) in specs:
        names.append(pname)
        defaults.append(default)
        bounds.append(bound)
        units.append(unit)
    return tuple(names), tuple(defaults), tuple(bounds), tuple(units)


_classic = _pack([
    ("R_s", _R), ("R_ct", _R), ("Q_g", _Q), ("n_g", _N),
    ("R_rec", _R), ("Q_mu", _Q), ("n_mu", _N),
])
_extended = _pack([
    ("R_s", _R), ("R_ct", _R), ("Q_g", _Q), ("n_g", _N),
    ("R_rec", _R), ("Q_mu", _Q), ("n_mu", _N),
    ("R_c", _R), ("Q_c", _Q), ("n_c", _N), ("sigma_W", _SIGMA),
    ("tau_D", _TAU_D),
])

PREDEFINED_MODELS: Dict[str, PredefinedModel] = {
    "classic": PredefinedModel(
        key="classic",
        label="Classic: Rs + (Rct||CPEg) + (Rrec||CPEmu)",
        func=model_classic,
        param_names=_classic[0], defaults=_classic[1],
        bounds=_classic[2], units=_classic[3],
    ),
    "extended": PredefinedModel(
        key="extended",
        label="Extended",
        func=model_extended,
        param_names=_extended[0], defaults=_extended[1],
        bounds=_extended[2], units=_extended[3],
    ),
}

# GUI combo box order: predefined models, then the custom-circuit option.
CUSTOM_MODEL_KEY = "custom"
CUSTOM_MODEL_LABEL = "Custom circuit"


# --------------------------------------------------------------------------
# Small preset circuits for quick pre-fits on a selected frequency region
# (used by the GUI "region pre-fit" to seed initial parameter values).
# --------------------------------------------------------------------------

def _m_rs_c(f, Rs, C):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    return Rs + 1.0 / (1j * 2.0 * np.pi * f * C)


def _m_rs_cpe(f, Rs, Q, n):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    return Rs + _z_cpe(2.0 * np.pi * f, Q, n)


def _m_rs_c_rp(f, Rs, C, Rp):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    zc = 1.0 / (1j * 2.0 * np.pi * f * C)
    return Rs + parallel(Rp, zc)


def _m_rs_cpe_rp(f, Rs, Q, n, Rp):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    zcpe = _z_cpe(2.0 * np.pi * f, Q, n)
    return Rs + parallel(Rp, zcpe)


def _m_rs_ws(f, Rs, sigma):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    return Rs + sigma * (1.0 - 1j) / np.sqrt(2.0 * np.pi * f)


def _m_rs_wf(f, Rs, Y0, B):
    """Legacy Y0/B parameterization of finite tanh, not the coth form."""
    f = require_positive_frequency(np.asarray(f, dtype=float))
    return Rs + finite_tanh_y0_b_impedance(2.0 * np.pi * f, Y0, B)


def _m_rs_w(f, Rs, sigma, tau_D):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    return Rs + finite_tanh_impedance(2.0 * np.pi * f, sigma, tau_D)


@dataclass(frozen=True)
class QuickFitPreset:
    label: str
    func: Callable
    param_names: Tuple[str, ...]
    p0: Tuple[float, ...]
    lower: Tuple[float, ...]
    upper: Tuple[float, ...]


# Lower bounds are 0 for every parameter: negative resistances or capacitors
# are not physical for these seed fits (the legacy code allowed Rs < 0).
QUICK_FIT_PRESETS: Dict[str, QuickFitPreset] = {
    "Rs-C": QuickFitPreset(
        "Rs-C", _m_rs_c, ("Rs", "C"), (10.0, 1e-6), (0.0, 0.0),
        (np.inf, np.inf)),
    "Rs-CPE": QuickFitPreset(
        "Rs-CPE", _m_rs_cpe, ("Rs", "Q", "n"), (10.0, 1e-6, 0.8),
        (0.0, 0.0, 0.5), (np.inf, np.inf, 1.0)),
    "Rs-(C//Rp)": QuickFitPreset(
        "Rs-(C//Rp)", _m_rs_c_rp, ("Rs", "C", "Rp"), (10.0, 1e-6, 100.0),
        (0.0, 0.0, 0.0), (np.inf, np.inf, np.inf)),
    "Rs-(CPE//Rp)": QuickFitPreset(
        "Rs-(CPE//Rp)", _m_rs_cpe_rp, ("Rs", "Q", "n", "Rp"),
        (10.0, 1e-6, 0.8, 100.0), (0.0, 0.0, 0.5, 0.0),
        (np.inf, np.inf, 1.0, np.inf)),
    "Rs-WS (semi-infinite)": QuickFitPreset(
        "Rs-WS (semi-infinite)", _m_rs_ws, ("Rs", "sigma"),
        (10.0, 1e-6), (0.0, 0.0), (np.inf, 1e9)),
    "Rs-WF (finite tanh; Y0/B)": QuickFitPreset(
        "Rs-WF (finite tanh; Y0/B)", _m_rs_wf,
        ("Rs", "Y0", "B"), (10.0, 1e-6, 1e-6),
        (0.0, 1e-20, 0.0), (np.inf, 1e15, 1e6)),
    "Rs-W (finite tanh)": QuickFitPreset(
        "Rs-W (finite tanh)", _m_rs_w, ("Rs", "sigma", "tau_D"),
        (10.0, 200.0, 3.0), (0.0, 0.0, 1e-12),
        (np.inf, 1e9, 1e9)),
}
