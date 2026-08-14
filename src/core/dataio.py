"""Impedance data and fit-result file I/O.

Supported spectrum text formats (one measurement per line):

* 3 columns: ``freq  Re(Z)  Im(Z)``
* 5 columns: ``freq  Re(Z)  Im(Z)  |Z|  phase`` (extra columns ignored)

Lines that do not start with a number (headers, comments) are skipped.
Fields may be separated by whitespace, tabs or commas.

Fit results are stored in a human-readable YAML result file
(:func:`write_result_file`) so that computed data stays separate from the
reusable circuit template files (``.ckt``).
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import yaml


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


# ----------------------------------------------------------------------
# Fit result files (human-readable YAML)
# ----------------------------------------------------------------------

RESULT_FILE_FORMAT = "impedance-fit-result"
RESULT_FILE_VERSION = 1
RESULT_FILE_SUFFIX = ".yaml"


def write_result_file(path, result, units=None, *, data_file=None,
                      model=None, circuit_file=None, weighting=None,
                      method=None):
    """Write a fit result to a human-readable YAML file.

    ``result`` is a ``core.fitting.FitResult``.  The file records what was
    fitted (data file, model/circuit, settings) and the outcome (parameter
    values with uncertainties, goodness-of-fit metrics).
    """
    params = {}
    for i, name in enumerate(result.param_names):
        entry = {
            "value": float(result.values[i]),
            "stderr": float(result.stderr[i]),
        }
        if units and i < len(units) and units[i]:
            entry["unit"] = units[i]
        if result.fixed[i]:
            entry["fixed"] = True
        params[name] = entry

    payload = {
        "format": RESULT_FILE_FORMAT,
        "version": RESULT_FILE_VERSION,
        "data_file": str(data_file) if data_file else None,
        "model": model,
        "circuit_file": str(circuit_file) if circuit_file else None,
        "weighting": weighting,
        "method": method,
        "converged": bool(result.success),
        "message": result.message,
        "nfev": result.nfev,
        "parameters": params,
        "metrics": {
            "SSR": result.metrics["SSR"],
            "WSSR": result.metrics.get("WSSR"),
            "RMSE": result.metrics["RMSE"],
            "relative_RMSE": result.metrics["Relative RMSE"],
            "data_points": int(result.metrics["Data points"]),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ("# Impedance fit result (computed data; circuit templates live "
            "in .ckt files)\n"
            + yaml.safe_dump(payload, sort_keys=False))
    path.write_text(text, encoding="utf-8")


def read_result_file(path) -> Dict:
    """Read a YAML fit result file back into a dict."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) \
            or payload.get("format") != RESULT_FILE_FORMAT:
        raise ValueError(f"{path} is not an impedance fit result file.")
    version = payload.get("version", 0)
    if version > RESULT_FILE_VERSION:
        raise ValueError(f"Unsupported result file version {version}.")
    return payload
