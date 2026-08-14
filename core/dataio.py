"""Impedance data file I/O.

Supported text formats (one measurement per line):

* 3 columns: ``freq  Re(Z)  Im(Z)``
* 5 columns: ``freq  Re(Z)  Im(Z)  |Z|  phase`` (extra columns ignored)

Lines that do not start with a number (headers, comments) are skipped.
Fields may be separated by whitespace, tabs or commas.
"""

from pathlib import Path
from typing import Tuple

import numpy as np


def load_impedance_data(filepath) -> Tuple[np.ndarray, np.ndarray]:
    """Load an impedance spectrum.

    Returns
    -------
    freq : ndarray, frequencies in Hz (strictly positive, as loaded)
    Z : ndarray complex, impedance in Ohm
    """
    filepath = Path(filepath)
    rows = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            first = line[0]
            # Skip header/comment lines: data rows start with a digit,
            # sign or decimal point.
            if not (first.isdigit() or first in "+-."):
                continue
            fields = line.replace(",", " ").split()
            try:
                values = [float(x) for x in fields]
            except ValueError:
                # Partially numeric line (e.g. trailing text): not data.
                continue
            rows.append(values)

    if not rows:
        raise ValueError(f"No valid data rows found in {filepath}")

    num_cols = {len(r) for r in rows}
    if len(num_cols) != 1:
        raise ValueError(
            f"Inconsistent column count in {filepath}: {sorted(num_cols)}")
    num_cols = num_cols.pop()
    if num_cols not in (3, 5):
        raise ValueError(f"Unsupported column count {num_cols} in {filepath} "
                         "(expected 3 or 5)")

    data = np.array(rows, dtype=float)
    freq = data[:, 0]
    Z = data[:, 1] + 1j * data[:, 2]

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite values in {filepath}")
    if np.any(freq <= 0):
        raise ValueError(f"Frequencies must be strictly positive in {filepath}")
    return freq, Z


def save_fit_curve(filepath, freq: np.ndarray, Z: np.ndarray):
    """Save a fitted/simulated curve as ``freq  Re(Z)  Im(Z)`` (tab separated)."""
    data = np.column_stack((freq, Z.real, Z.imag))
    np.savetxt(filepath, data, delimiter="\t",
               header="freq(Hz)\tRe(Z)/Ohm\tIm(Z)/Ohm", comments="")


def format_result_text(param_names, values, stderr, units, metrics) -> str:
    """Render a human-readable fit report (same layout as the legacy tool)."""
    lines = ["===== Fit results ====="]
    for i, name in enumerate(param_names):
        unit = units[i] if i < len(units) else ""
        err = stderr[i] if stderr is not None else 0.0
        lines.append(f"{name:8s} = {values[i]:.4e} +/- {err:.4e} {unit}")
    if metrics is not None:
        lines.append("")
        lines.append("===== Goodness of fit =====")
        lines.append(f"Sum of squared residuals (SSR): {metrics['SSR']:.4e}")
        if metrics.get("WSSR") is not None:
            lines.append(f"Weighted SSR (WSSR): {metrics['WSSR']:.4e}")
        lines.append(f"Root mean square error (RMSE): {metrics['RMSE']:.4e} Ohm")
        lines.append(f"Relative RMSE: {metrics['Relative RMSE']:.6%}")
        lines.append(f"Data points: {metrics['Data points']}")
    return "\n".join(lines) + "\n"
