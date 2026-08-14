"""Predefined equivalent-circuit models.

Model functions take ``f`` (Hz, array-like) as first argument followed by the
model parameters as floats, and return the complex impedance array.

Models
------
classic  : R_s + (R_ct || CPE_g) + (R_rec || CPE_mu)
           Typical three-contribution spectrum: series resistance, a
           high-frequency charge-transfer arc and a low-frequency
           recombination arc (common for e.g. perovskite solar cells).
extended : classic + grain-boundary branch in parallel with
           (R_rec + Warburg diffusion):
           R_s + (R_ct || CPE_g) + ((R_rec + W) || (R_gb || CPE_gb))
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from .elements import parallel, require_positive_frequency


def _z_cpe(omega: np.ndarray, Q: float, n: float) -> np.ndarray:
    """CPE impedance: Z = 1 / (Q * (j*omega)^n)."""
    return 1.0 / (Q * (1j * omega) ** n)


def model_classic(f, R_s, R_ct, C_g, n_g, R_rec, C_mu, n_mu):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    omega = 2.0 * np.pi * f
    Z_ct = parallel(R_ct, _z_cpe(omega, C_g, n_g))
    Z_rec = parallel(R_rec, _z_cpe(omega, C_mu, n_mu))
    return R_s + Z_ct + Z_rec


def model_extended(f, R_s, R_ct, C_g, n_g, R_rec, C_mu, n_mu,
                   R_gb, C_gb, n_gb, sigma_W):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    omega = 2.0 * np.pi * f
    Z_ct = parallel(R_ct, _z_cpe(omega, C_g, n_g))
    Z_rec = parallel(R_rec, _z_cpe(omega, C_mu, n_mu))
    Z_W = sigma_W * (1.0 - 1j) / np.sqrt(omega)  # semi-infinite Warburg
    Z_gb = parallel(R_gb, _z_cpe(omega, C_gb, n_gb))
    Z_mid = parallel(Z_rec + Z_W, Z_gb)
    return R_s + Z_ct + Z_mid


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
_C = (1e-6, (1e-20, 0.1), "F")
_N = (0.8, (0.5, 1.0), "")
_SIGMA = (1e-6, (0.0, 1e-3), "Ohm*s^(-1/2)")


def _pack(specs):
    names, defaults, bounds, units = [], [], [], []
    for pname, (default, bound, unit) in specs:
        names.append(pname)
        defaults.append(default)
        bounds.append(bound)
        units.append(unit)
    return tuple(names), tuple(defaults), tuple(bounds), tuple(units)


_classic = _pack([
    ("R_s", _R), ("R_ct", _R), ("C_g", _C), ("n_g", _N),
    ("R_rec", _R), ("C_mu", _C), ("n_mu", _N),
])
_extended = _pack([
    ("R_s", _R), ("R_ct", _R), ("C_g", _C), ("n_g", _N),
    ("R_rec", _R), ("C_mu", _C), ("n_mu", _N),
    ("R_gb", _R), ("C_gb", _C), ("n_gb", _N), ("sigma_W", _SIGMA),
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
        label="Extended: classic + grain-boundary branch + Warburg",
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


def _m_rs_wo(f, Rs, Y0, B):
    f = require_positive_frequency(np.asarray(f, dtype=float))
    sqrt_s = np.sqrt(1j * 2.0 * np.pi * f)
    return Rs + np.tanh(B * sqrt_s) / (Y0 * sqrt_s)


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
    "Rs-Ws": QuickFitPreset(
        "Rs-Ws", _m_rs_ws, ("Rs", "sigma"), (10.0, 1e-6), (0.0, 0.0),
        (np.inf, np.inf)),
    "Rs-Wo": QuickFitPreset(
        "Rs-Wo", _m_rs_wo, ("Rs", "Y0", "B"), (10.0, 1e-6, 1e-6),
        (0.0, 0.0, 0.0), (np.inf, np.inf, np.inf)),
}
