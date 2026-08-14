"""Circuit element definitions and their impedance formulas.

All formulas use the angular frequency omega = 2*pi*f and the electrical
engineering convention Z = V/I with the +j*omega*t phasor convention
(capacitors have negative imaginary impedance).

Supported elements
------------------
R  : Resistor                    Z = R
C  : Capacitor                   Z = 1 / (j*omega*C)
L  : Inductor                    Z = j*omega*L
Q  : CPE (constant phase elem.)  Z = 1 / (Q * (j*omega)^n), 0.5 <= n <= 1
W  : Warburg (semi-infinite)     Z = sigma * (1 - j) / sqrt(omega)
WF : Warburg (finite length,     Z = tanh(B*sqrt(j*omega)) / (Y0*sqrt(j*omega))
     open/transmissive boundary)

Note: the legacy code added a small epsilon (1e-12) inside the square roots
of the Warburg formulas to avoid singularities at f = 0.  This distorts the
low-frequency response; instead this module requires strictly positive
frequencies, which is always true for measured impedance spectra.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import numpy as np


class ElementType(Enum):
    RESISTOR = "R"
    CAPACITOR = "C"
    INDUCTOR = "L"
    CPE = "Q"
    WARBURG = "W"
    WARBURG_FINITE = "WF"


@dataclass(frozen=True)
class ElementSpec:
    """Static description of an element type: parameter names, default
    values, fitting bounds and physical units (aligned by index)."""
    params: Tuple[str, ...]
    defaults: Tuple[float, ...]
    bounds: Tuple[Tuple[float, float], ...]
    units: Tuple[str, ...]


ELEMENT_SPECS: Dict[ElementType, ElementSpec] = {
    ElementType.RESISTOR: ElementSpec(
        ("R",), (10.0,), ((0.0, 1e15),), ("Ohm",)),
    ElementType.CAPACITOR: ElementSpec(
        ("C",), (1e-6,), ((1e-20, 0.1),), ("F",)),
    ElementType.INDUCTOR: ElementSpec(
        ("L",), (1e-6,), ((0.0, 1.0),), ("H",)),
    ElementType.CPE: ElementSpec(
        ("Q", "n"), (1e-6, 0.8), ((1e-20, 0.1), (0.5, 1.0)),
        ("F*s^(n-1)", "")),
    ElementType.WARBURG: ElementSpec(
        ("sigma",), (1e-6,), ((0.0, 1e-3),), ("Ohm*s^(-1/2)",)),
    ElementType.WARBURG_FINITE: ElementSpec(
        ("Y0", "B"), (1e-6, 1e-6), ((0.0, 1e-3), (0.0, 1e-3)),
        ("S*s^(-1/2)", "s^(1/2)")),
}


def require_positive_frequency(f: np.ndarray) -> np.ndarray:
    """Return f as a float array, raising if any value is not positive."""
    f = np.asarray(f, dtype=float)
    if f.size == 0:
        raise ValueError("Frequency array is empty.")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("Frequencies must be finite and strictly positive.")
    return f


def element_impedance(elem_type: ElementType, f: np.ndarray,
                      values: Dict[str, float]) -> np.ndarray:
    """Compute the impedance of a single element.

    Parameters
    ----------
    elem_type : ElementType
    f : array-like, strictly positive frequencies in Hz
    values : mapping of parameter name -> value for this element
    """
    f = require_positive_frequency(f)
    omega = 2.0 * np.pi * f

    if elem_type == ElementType.RESISTOR:
        return np.full_like(f, values["R"], dtype=complex)

    if elem_type == ElementType.CAPACITOR:
        return 1.0 / (1j * omega * values["C"])

    if elem_type == ElementType.INDUCTOR:
        return 1j * omega * values["L"]

    if elem_type == ElementType.CPE:
        # Z = 1 / (Q * (j*omega)^n); numpy complex power uses the principal
        # branch: (j*omega)^n = omega^n * exp(j*n*pi/2)
        return 1.0 / (values["Q"] * (1j * omega) ** values["n"])

    if elem_type == ElementType.WARBURG:
        # Semi-infinite diffusion: Z = sigma*(1 - j)/sqrt(omega)
        return values["sigma"] * (1.0 - 1j) / np.sqrt(omega)

    if elem_type == ElementType.WARBURG_FINITE:
        # Finite-length Warburg with transmissive (open) boundary:
        # Z = tanh(B*sqrt(s)) / (Y0*sqrt(s)), s = j*omega
        sqrt_s = np.sqrt(1j * omega)
        return np.tanh(values["B"] * sqrt_s) / (values["Y0"] * sqrt_s)

    raise ValueError(f"Unsupported element type: {elem_type}")


def parallel(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Parallel combination of two impedances."""
    return 1.0 / (1.0 / z1 + 1.0 / z2)
