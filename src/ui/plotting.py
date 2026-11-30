"""Matplotlib figure builders shared by the CLI and the GUI.

These functions only construct ``matplotlib.figure.Figure`` objects; they do
not depend on any GUI toolkit.  The CLI renders them to files or an
interactive window, the GUI embeds them in a tkinter canvas.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.figure import Figure

#: Cycle of colors used to distinguish multiple data sets.
DATA_COLORS = ["blue", "green", "orange", "purple", "brown", "pink", "gray",
               "olive", "cyan"]


def make_nyquist_bode_figure(
        data_sets: Sequence[Tuple[str, np.ndarray, np.ndarray]],
        current: Optional[str] = None,
        fit: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
        fig: Optional[Figure] = None,
        figsize=(9, 6), dpi=100) -> Figure:
    """Build the standard Nyquist + Bode figure.

    Parameters
    ----------
    data_sets : list of (label, freq, Z)
    current : label of the highlighted data set (ignored when ``fit`` given)
    fit : optional (freq, Z_fit, label); when given, only the data set that
        belongs to the fit (the first entry of ``data_sets``) is drawn
        together with the fitted curve.
    fig : optional existing Figure to redraw into (used by the GUI).
    """
    if fig is None:
        fig = Figure(figsize=figsize, dpi=dpi)
    else:
        fig.clear()
    ax1 = fig.add_subplot(2, 1, 1)
    ax2 = fig.add_subplot(2, 1, 2)

    if fit is None:
        ax2_twin = ax2.twinx()
        for idx, (name, freq, Z) in enumerate(data_sets):
            color = DATA_COLORS[idx % len(DATA_COLORS)]
            is_current = name == current
            ms = 8 if is_current else 4
            alpha = 1.0 if is_current else 0.6
            prefix = "[Current] " if is_current else ""
            ax1.plot(Z.real, -Z.imag, "o", markerfacecolor="white",
                     markeredgecolor=color, markersize=ms, alpha=alpha,
                     label=f"{prefix}{name}")
            ax2.loglog(freq, np.abs(Z), "o", markerfacecolor="white",
                       markeredgecolor=color, markersize=ms, alpha=alpha)
            ax2_twin.semilogx(freq, np.angle(Z, deg=True), "s",
                              markerfacecolor="white", markeredgecolor=color,
                              markersize=ms, alpha=alpha)
        ax1.set_title("Nyquist Plot")
        ax1.legend()
        _style_bode(ax2, ax2_twin, twin_grid=True)
    else:
        name, freq, Z_exp = data_sets[0]
        freq_fit, Z_fit, fit_label = fit
        ax1.plot(Z_exp.real, -Z_exp.imag, "o", markerfacecolor="white",
                 markeredgecolor="royalblue", markersize=4, label=name or "data")
        ax1.plot(Z_fit.real, -Z_fit.imag, "-", color="crimson", linewidth=1.5,
                 label=fit_label)
        ax1.set_title("Nyquist Plot")
        ax1.legend(loc="best", frameon=False)

        ax2.loglog(freq, np.abs(Z_exp), "o", markerfacecolor="white",
                   markeredgecolor="tab:blue", markersize=4, label="|Z| data")
        ax2.loglog(freq_fit, np.abs(Z_fit), "-", color="tab:blue",
                   linewidth=1.5, label=f"|Z| {fit_label}")
        ax2_twin = ax2.twinx()
        ax2_twin.semilogx(freq, np.angle(Z_exp, deg=True), "s",
                          markerfacecolor="white", markeredgecolor="tab:red",
                          markersize=4, label="Phase data")
        ax2_twin.semilogx(freq_fit, np.angle(Z_fit, deg=True), "-",
                          color="tab:red", linewidth=1.5,
                          label=f"Phase {fit_label}")
        _style_bode(ax2, ax2_twin, twin_grid=False)
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=2, frameon=False)

    ax1.set_xlabel("Z' (Ohm)")
    ax1.set_ylabel("-Z'' (Ohm)")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.axis("equal")

    ax1.grid(False, which="both")
    ax2.grid(False, which="both")
    ax2_twin.grid(False, which="both")
    
    fig.tight_layout()
    return fig


def _style_bode(ax2, ax2_twin, twin_grid):
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("|Z| (Ohm)", color="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:blue")
    ax2.grid(True, linestyle="--", alpha=0.6, which="both")
    ax2_twin.set_ylabel("Phase (deg)", color="tab:red")
    ax2_twin.tick_params(axis="y", labelcolor="tab:red")
    if twin_grid:
        ax2_twin.grid(True, linestyle="--", alpha=0.6)
    ax2_twin.invert_yaxis()  # 0 deg at the bottom


def make_residual_figure(freq: np.ndarray, Z_exp: np.ndarray,
                         Z_fit: np.ndarray, fig: Optional[Figure] = None,
                         figsize=(7, 4), dpi=100) -> Figure:
    """Residuals (real/imag) versus frequency."""
    if fig is None:
        fig = Figure(figsize=figsize, dpi=dpi)
    else:
        fig.clear()
    ax = fig.add_subplot(1, 1, 1)
    resid_real = Z_exp.real - Z_fit.real
    resid_imag = Z_exp.imag - Z_fit.imag
    ax.semilogx(freq, resid_real, "o-", markersize=3, label="Real residual",
                color="green")
    ax.semilogx(freq, resid_imag, "s-", markersize=3, label="Imag residual",
                color="purple")
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Residual (Ohm)")
    ax.set_title("Fit residuals vs frequency")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.6)

    ax.grid(False)

    fig.tight_layout()
    return fig
