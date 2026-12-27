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
W  : Finite tanh diffusion      Z = RD*tanh(sqrt(j*omega*tau_D))
                                   / sqrt(j*omega*tau_D)
                               RD = sigma*sqrt(2*tau_D)
WS : Warburg (semi-infinite)    Z = sigma * (1 - j) / sqrt(omega)
WF : Legacy finite tanh form    Z = tanh(B*sqrt(j*omega)) / (Y0*sqrt(j*omega))

WF retains its Y0/B fields for existing custom circuits.  W exposes the
Warburg coefficient and diffusion time directly; the equivalent mapping is
B = sqrt(tau_D), Y0 = 1/(sqrt(2)*sigma).  Both have a finite resistive
low-frequency limit.  Neither element implements the divergent coth form.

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
    WARBURG_SEMI_INFINITE = "WS"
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
        ("sigma", "tau_D"), (200.0, 3.0),
        ((0.0, 1e9), (1e-12, 1e9)), ("Ohm*s^(-1/2)", "s")),
    ElementType.WARBURG_SEMI_INFINITE: ElementSpec(
        ("sigma",), (1e-6,), ((0.0, 1e9),), ("Ohm*s^(-1/2)",)),
    ElementType.WARBURG_FINITE: ElementSpec(
        ("Y0", "B"), (1e-6, 1e-6), ((1e-20, 1e15), (0.0, 1e6)),
        ("S*s^(1/2)", "s^(1/2)")),
}


def require_positive_frequency(f: np.ndarray) -> np.ndarray:
    """Return f as a float array, raising if any value is not positive."""
    f = np.asarray(f, dtype=float)
    if f.size == 0:
        raise ValueError("Frequency array is empty.")
    if not np.all(np.isfinite(f)) or np.any(f <= 0):
        raise ValueError("Frequencies must be finite and strictly positive.")
    return f


def _tanh_over_z(z: np.ndarray) -> np.ndarray:
    """Stable tanh(z)/z for the finite-diffusion root Re(z) >= 0."""
    z = np.asarray(z, dtype=complex)
    small = np.abs(z) < 1e-3
    ratio = np.empty_like(z, dtype=complex)
    z2 = z[small] ** 2
    ratio[small] = 1.0 - z2 / 3.0 + 2.0 * z2**2 / 15.0 - 17.0 * z2**3 / 315.0
    remaining = z[~small]
    decay = np.exp(-2.0 * remaining)
    ratio[~small] = -np.expm1(-2.0 * remaining) / ((1.0 + decay) * remaining)
    return ratio


def finite_tanh_y0_b_impedance(omega: np.ndarray, Y0: float,
                               B: float) -> np.ndarray:
    """Stable legacy tanh(B*sqrt(j*omega))/(Y0*sqrt(j*omega))."""
    z = B * np.sqrt(1j * np.asarray(omega, dtype=float))
    return (B / Y0) * _tanh_over_z(z)


def finite_tanh_impedance(omega: np.ndarray, sigma: float,
                          tau_D: float) -> np.ndarray:
    """Finite tanh diffusion, parameterized by sigma and tau_D.

    ``omega`` is angular frequency in rad/s.  The small-argument expansion
    keeps tanh(z)/z well defined as tau_D approaches zero.  An explicit zero
    time is the continuous zero-impedance limit at fixed sigma, although
    fitting bounds keep tau_D strictly positive.
    """
    omega = np.asarray(omega, dtype=float)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")
    if not np.isfinite(tau_D) or tau_D < 0:
        raise ValueError("tau_D must be finite and nonnegative.")
    if sigma == 0 or tau_D == 0:
        return np.zeros_like(omega, dtype=complex)
    z = np.sqrt(1j * omega * tau_D)
    return sigma * np.sqrt(2.0 * tau_D) * _tanh_over_z(z)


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
        return finite_tanh_impedance(omega, values["sigma"], values["tau_D"])

    if elem_type == ElementType.WARBURG_SEMI_INFINITE:
        # Semi-infinite diffusion: Z = sigma*(1 - j)/sqrt(omega)
        return values["sigma"] * (1.0 - 1j) / np.sqrt(omega)

    if elem_type == ElementType.WARBURG_FINITE:
        # Legacy finite tanh parameterization; preserve Y0/B semantics.
        # Z = tanh(B*sqrt(s)) / (Y0*sqrt(s)), s = j*omega
        return finite_tanh_y0_b_impedance(omega, values["Y0"], values["B"])

    raise ValueError(f"Unsupported element type: {elem_type}")


def parallel(z1: np.ndarray, z2: np.ndarray) -> np.ndarray:
    """Parallel combination of two impedances."""
    return 1.0 / (1.0 / z1 + 1.0 / z2)
