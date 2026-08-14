"""Non-linear least-squares fitting of impedance models (UI-independent).

The complex residual at each frequency is split into its real and imaginary
parts, scaled by ``sqrt(weight)``, and minimized with
``scipy.optimize.least_squares``.

Weighting schemes
-----------------
kind         weight w_i (objective term is w_i * |Z_exp - Z_calc|^2)
"unit"         1
"proportional" 1 / |Z_base|
"modulus"      1 / |Z_base|^2     (classic modulus weighting)

The base is either the measured data (``base="data"``, fixed during the
iteration) or the current model values (``base="model"``, iteratively
re-evaluated).  The legacy tool additionally listed a "Special" scheme that
silently fell back to unit weighting; it has been removed.

Uncertainty estimation
----------------------
Parameter covariance is approximated as ``V diag(1/s_i^2) V^T * SSR_w / dof``
from the SVD of the Jacobian J of the weighted residuals (the same method
``scipy.optimize.curve_fit`` uses), with ``dof = 2N - n_free``.  The legacy
code inverted ``J^T J`` directly, which is numerically singular for typical
EIS parameter scalings (C ~ 1e-8 F next to R ~ 1e3 Ohm); the SVD approach is
robust to that and reproduces the reference uncertainties.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

WEIGHT_KINDS = ("unit", "proportional", "modulus")
WEIGHT_BASES = ("data", "model")


@dataclass(frozen=True)
class WeightSpec:
    kind: str = "modulus"   # unit | proportional | modulus
    base: str = "data"      # data | model

    def __post_init__(self):
        if self.kind not in WEIGHT_KINDS:
            raise ValueError(f"Unknown weight kind '{self.kind}', "
                             f"expected one of {WEIGHT_KINDS}")
        if self.base not in WEIGHT_BASES:
            raise ValueError(f"Unknown weight base '{self.base}', "
                             f"expected one of {WEIGHT_BASES}")

    @property
    def label(self) -> str:
        return f"{self.base}-{self.kind}"


@dataclass
class FitConfig:
    method: str = "trf"          # trf | dogbox (bounded) or lm (unbounded)
    max_nfev: int = 10000
    weight: WeightSpec = field(default_factory=WeightSpec)


@dataclass
class FitResult:
    param_names: List[str]
    values: np.ndarray           # all parameters (fixed ones at their value)
    stderr: np.ndarray           # 1-sigma errors; 0 for fixed parameters
    fixed: List[bool]
    free_indices: List[int]
    success: bool
    message: str
    nfev: int
    Z_fit: np.ndarray
    metrics: Dict[str, float]


def compute_sqrt_weights(spec: WeightSpec, mag_data: np.ndarray,
                         mag_calc: np.ndarray) -> np.ndarray:
    """sqrt of the residual weights for one residual evaluation."""
    base = mag_data if spec.base == "data" else mag_calc
    base = np.maximum(base, np.finfo(float).tiny)
    if spec.kind == "unit":
        return np.ones_like(base)
    if spec.kind == "proportional":
        return 1.0 / np.sqrt(base)
    # modulus
    return 1.0 / base


def goodness_of_fit(Z_exp: np.ndarray, Z_fit: np.ndarray,
                    sqrt_w: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Unweighted goodness-of-fit metrics (plus WSSR if weights are given).

    SSR, RMSE and Relative RMSE are always computed unweighted so that
    results with different weighting schemes remain comparable.
    """
    resid_real = Z_exp.real - Z_fit.real
    resid_imag = Z_exp.imag - Z_fit.imag
    ssr = float(np.sum(resid_real**2 + resid_imag**2))
    n_points = Z_exp.size
    rmse = float(np.sqrt(ssr / (2 * n_points)))
    mag2 = Z_exp.real**2 + Z_exp.imag**2
    rel = float(np.sqrt(np.mean((resid_real**2 + resid_imag**2)
                                / np.maximum(mag2, np.finfo(float).tiny))))
    metrics = {
        "SSR": ssr,
        "WSSR": None,
        "RMSE": rmse,
        "Relative RMSE": rel,
        "Data points": n_points,
    }
    if sqrt_w is not None:
        metrics["WSSR"] = float(np.sum((resid_real * sqrt_w) ** 2
                                       + (resid_imag * sqrt_w) ** 2))
    return metrics


def fit_impedance(freq: np.ndarray, Z_exp: np.ndarray,
                  model_func: Callable, param_names: Sequence[str],
                  p0: Sequence[float], lower: Sequence[float],
                  upper: Sequence[float],
                  fixed: Optional[Sequence[bool]] = None,
                  config: Optional[FitConfig] = None) -> FitResult:
    """Fit a model to measured impedance data.

    Parameters
    ----------
    freq, Z_exp : measured spectrum (freq strictly positive, Hz)
    model_func : callable ``f(freq, *params) -> complex ndarray``
    param_names, p0, lower, upper : aligned parameter definitions
    fixed : optional bool list; fixed parameters stay at their p0 value
    config : FitConfig (method, max_nfev, weighting)
    """
    config = config or FitConfig()
    freq = np.asarray(freq, dtype=float)
    Z_exp = np.asarray(Z_exp, dtype=complex)
    param_names = list(param_names)
    n_params = len(param_names)
    p0 = np.asarray(p0, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if not (len(p0) == len(lower) == len(upper) == n_params):
        raise ValueError("p0, lower, upper must match the parameter count.")
    if fixed is None:
        fixed = [False] * n_params
    fixed = list(fixed)
    if len(fixed) != n_params:
        raise ValueError("fixed must match the parameter count.")

    free_indices = [i for i, fx in enumerate(fixed) if not fx]
    if not free_indices:
        raise ValueError("No free parameters to fit.")

    if config.method == "lm":
        if np.any(np.isfinite(lower)) or np.any(np.isfinite(upper)):
            # Levenberg-Marquardt cannot honor bounds; same policy as the
            # legacy tool: warn and ignore them.
            import warnings
            warnings.warn("method='lm' does not support parameter bounds; "
                          "bounds are ignored.", stacklevel=2)
        use_bounds = False
    elif config.method in ("trf", "dogbox"):
        use_bounds = True
    else:
        raise ValueError(f"Unknown method '{config.method}' "
                         "(expected trf, dogbox or lm).")

    fixed_values = [p0[i] if fixed[i] else None for i in range(n_params)]
    p0_free = p0[free_indices]
    lower_free = lower[free_indices]
    upper_free = upper[free_indices]
    mag_exp = np.abs(Z_exp)

    def assemble(free_params):
        all_params = list(p0)
        for k, i in enumerate(free_indices):
            all_params[i] = free_params[k]
        return np.asarray(all_params)

    def residuals(free_params):
        Z_calc = np.asarray(model_func(freq, *assemble(free_params)),
                            dtype=complex)
        sqrt_w = compute_sqrt_weights(config.weight, mag_exp, np.abs(Z_calc))
        resid_real = (Z_exp.real - Z_calc.real) * sqrt_w
        resid_imag = (Z_exp.imag - Z_calc.imag) * sqrt_w
        return np.concatenate((resid_real, resid_imag))

    if use_bounds:
        result = least_squares(residuals, p0_free,
                               bounds=(lower_free, upper_free),
                               method=config.method, max_nfev=config.max_nfev)
    else:
        result = least_squares(residuals, p0_free, method="lm",
                               max_nfev=config.max_nfev)

    values = assemble(result.x)

    # Covariance of the free parameters, following scipy.optimize.curve_fit:
    # an SVD pseudo-inverse of the Jacobian itself,
    #     pcov = V diag(1/s_i^2) V^T * s_sq,  s_sq = (2 * cost) / dof
    # (scipy defines cost = 0.5 * ||r||^2).  The legacy code used
    # inv(J^T J); that matrix is the square of cond(J) and is numerically
    # singular for typical parameter scalings (e.g. C ~ 1e-8 next to
    # R ~ 1e3), while a plain pinv(J^T J) truncates legitimate directions.
    # The SVD of J is robust to the parameter scaling and reproduces the
    # reference uncertainties of the original tool.
    n_resid = 2 * freq.size
    dof = n_resid - len(free_indices)
    pcov_free = np.zeros((len(free_indices), len(free_indices)))
    if dof > 0 and result.jac is not None:
        try:
            J = np.asarray(result.jac)
            _, s, VT = np.linalg.svd(J, full_matrices=False)
            threshold = np.finfo(float).eps * max(J.shape) * s[0]
            s = s[s > threshold]
            VT = VT[:s.size]
            pcov_free = np.dot(VT.T / s**2, VT) * (2.0 * result.cost / dof)
        except np.linalg.LinAlgError:
            pass

    pcov = np.zeros((n_params, n_params))
    for a, i in enumerate(free_indices):
        for b, j in enumerate(free_indices):
            pcov[i, j] = pcov_free[a, b]
    stderr = np.array([np.sqrt(pcov[i, i]) if pcov[i, i] > 0 else 0.0
                       for i in range(n_params)])

    Z_fit = np.asarray(model_func(freq, *values), dtype=complex)
    sqrt_w_final = compute_sqrt_weights(config.weight, mag_exp, np.abs(Z_fit))
    metrics = goodness_of_fit(Z_exp, Z_fit,
                              None if config.weight.kind == "unit"
                              else sqrt_w_final)

    return FitResult(
        param_names=param_names,
        values=values,
        stderr=stderr,
        fixed=fixed,
        free_indices=free_indices,
        success=bool(result.success),
        message=str(result.message),
        nfev=int(result.nfev),
        Z_fit=Z_fit,
        metrics=metrics,
    )
