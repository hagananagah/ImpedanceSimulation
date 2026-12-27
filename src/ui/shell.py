"""Interactive terminal shell for the impedance fitting tool.

Started when ``main.py`` is invoked without arguments (e.g. via
``cli.bat``).  The shell stays resident and waits for commands:

    impedance> load "dataset/sample.txt"
    impedance> circuit classic
    impedance> param Rs_R 30
    impedance> fit
    impedance> plot
    impedance> help

``help`` lists all commands, ``help CMD`` shows details.  Everything is a
thin layer over the UI-independent ``core`` package, exactly like the
one-shot argument interface in :mod:`ui.cli`.
"""

import cmd
import glob
import shlex
import sys
from pathlib import Path

import numpy as np

from core import (FitConfig, WeightSpec, circuit_to_expression, fit_impedance,
                  format_result_text, load_circuit_file, load_impedance_data,
                  render_circuit, resolve_circuit_path, save_fit_curve,
                  write_result_file)

from .parameter_names import resolve_parameter_name

WEIGHT_KINDS = ("unit", "proportional", "modulus")
WEIGHT_BASES = ("data", "model")
METHODS = ("trf", "dogbox", "lm")

INTRO = """Impedance Simulation interactive shell.
Type 'help' to list commands, 'help CMD' for details, 'exit' to quit.
Typical flow: load FILE -> circuit classic -> fit -> plot."""


def _split(arg):
    """Split a command line, keeping Windows paths (backslashes) intact."""
    return [p.strip('"').strip("'") for p in shlex.split(arg, posix=False)]


class ImpedanceShell(cmd.Cmd):
    intro = INTRO
    prompt = "impedance> "

    def __init__(self):
        super().__init__()
        self.data_sets = {}          # name -> (freq, Z)
        self.current_name = None
        self.node = None             # loaded circuit tree
        self.param_names = []
        self.units = []
        self.param_state = {}        # name -> [value, lower, upper, fixed]
        self.circuit_source = None
        self.weight_kind = "modulus"
        self.weight_base = "data"
        self.method = "trf"
        self.maxfev = 10000
        self.fmin = None             # fit range limits
        self.fmax = None
        self.result = None           # last FitResult
        self._fit_data = None        # (name, freq, Z_exp) used for the fit
        self._overlay = None         # (freq, Z, label) drawn over the data

    # ------------------------------------------------------------- internals
    def emptyline(self):
        pass  # do not repeat the last command on a bare Enter

    @staticmethod
    def _error(msg):
        print(f"error: {msg}", file=sys.stderr)

    def _current_data(self):
        if self.current_name is None:
            return None, None
        return self.data_sets[self.current_name]

    def _need_circuit(self) -> bool:
        if self.node is None:
            self._error("no circuit loaded; use 'circuit classic' or a "
                        ".ckt file")
            return False
        return True

    def _need_data(self) -> bool:
        if self.current_name is None:
            self._error("no data loaded; use 'load FILE'")
            return False
        return True

    def _clear_fit(self):
        self.result = None
        self._fit_data = None
        self._overlay = None

    # ------------------------------------------------------------------- data
    def do_load(self, arg):
        """load FILE [FILE ...] -- load impedance data files (3 or 5 columns:
        freq, Re(Z), Im(Z), ...).  Wildcards allowed; quote paths with
        spaces.  The last file loaded becomes the current data set."""
        paths = []
        for token in _split(arg):
            matches = sorted(glob.glob(token))
            paths.extend(matches if matches else [token])
        if not paths:
            self._error("usage: load FILE [FILE ...]")
            return
        for path in paths:
            try:
                freq, Z = load_impedance_data(path)
            except (OSError, ValueError) as exc:
                self._error(f"cannot load {path}: {exc}")
                continue
            name = Path(path).name
            base, count = name, 1
            while name in self.data_sets:
                name = f"{base}_{count}"
                count += 1
            self.data_sets[name] = (freq, Z)
            self.current_name = name
            print(f"loaded '{name}' ({freq.size} points, "
                  f"{freq.min():g} Hz .. {freq.max():g} Hz)")
        self._clear_fit()

    def do_list(self, arg):
        """list -- list all loaded data sets (the current one is marked)."""
        if not self.data_sets:
            print("no data sets loaded")
            return
        for name, (freq, _Z) in self.data_sets.items():
            mark = "*" if name == self.current_name else " "
            print(f" {mark} {name}  ({freq.size} points)")

    def do_use(self, arg):
        """use NAME -- make NAME the current data set (see 'list')."""
        tokens = _split(arg)
        if len(tokens) != 1 or tokens[0] not in self.data_sets:
            self._error("usage: use NAME  (see 'list')")
            return
        self.current_name = tokens[0]
        self._clear_fit()
        print(f"current data set: {self.current_name}")

    def do_drop(self, arg):
        """drop NAME -- remove a data set; 'drop all' removes everything."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: drop NAME|all")
            return
        if tokens[0] == "all":
            self.data_sets.clear()
            self.current_name = None
            self._clear_fit()
            print("all data sets removed")
            return
        if tokens[0] not in self.data_sets:
            self._error(f"no data set named '{tokens[0]}'")
            return
        del self.data_sets[tokens[0]]
        if self.current_name == tokens[0]:
            self.current_name = (next(iter(self.data_sets))
                                 if self.data_sets else None)
            self._clear_fit()
        print(f"removed '{tokens[0]}'")

    # ---------------------------------------------------------------- circuit
    def do_circuit(self, arg):
        """circuit NAME_OR_PATH -- load a circuit template (.ckt).  Bare
        names (classic, extended, your own files) resolve inside the
        bundled circuit folder src/circuit."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: circuit NAME_OR_PATH")
            return
        try:
            path = resolve_circuit_path(tokens[0])
            node, state = load_circuit_file(path)
        except (FileNotFoundError, ValueError) as exc:
            self._error(str(exc))
            return
        self.node = node
        table = node.parameter_table()
        self.param_names = [row[0] for row in table]
        self.units = [row[3] for row in table]
        self.param_state = {name: list(values)
                            for name, values in state.items()}
        self.circuit_source = str(path)
        self._clear_fit()
        print(f"Circuit: {circuit_to_expression(node)}  (from {path})")
        print(render_circuit(node))

    def do_draw(self, arg):
        """draw -- print an ASCII diagram of the loaded circuit."""
        if not self._need_circuit():
            return
        print(f"Circuit: {circuit_to_expression(self.node)}\n")
        print(render_circuit(self.node))

    # -------------------------------------------------------------- parameters
    def do_params(self, arg):
        """params -- show the parameter table of the loaded circuit."""
        if not self._need_circuit():
            return
        print(f"{'name':<12} {'value':>12} {'lower':>12} {'upper':>12}  "
              f"{'fixed':<6} unit")
        for name, unit in zip(self.param_names, self.units):
            value, lo, hi, fixed = self.param_state[name]
            print(f"{name:<12} {value:>12.4g} {lo:>12.4g} {hi:>12.4g}  "
                  f"{'yes' if fixed else '':<6} {unit}")

    def _param_entry(self, name):
        if not self._need_circuit():
            return None
        name = resolve_parameter_name(name, self.param_state)
        if name not in self.param_state:
            self._error(f"unknown parameter '{name}' "
                        f"(available: {', '.join(self.param_names)})")
            return None
        return self.param_state[name]

    def do_param(self, arg):
        """param NAME VALUE [LOWER UPPER] -- set the initial value of a
        parameter, optionally its fit bounds too."""
        tokens = _split(arg)
        if len(tokens) not in (2, 4):
            self._error("usage: param NAME VALUE [LOWER UPPER]")
            return
        entry = self._param_entry(tokens[0])
        if entry is None:
            return
        try:
            values = [float(t) for t in tokens[1:]]
        except ValueError:
            self._error("VALUE/LOWER/UPPER must be numbers")
            return
        entry[0] = values[0]
        if len(values) == 3:
            entry[1], entry[2] = values[1], values[2]
        print(f"{tokens[0]} = {entry[0]:g}  (bounds {entry[1]:g} .. "
              f"{entry[2]:g})")

    def do_bounds(self, arg):
        """bounds NAME LOWER UPPER -- set the fit bounds of a parameter."""
        tokens = _split(arg)
        if len(tokens) != 3:
            self._error("usage: bounds NAME LOWER UPPER")
            return
        entry = self._param_entry(tokens[0])
        if entry is None:
            return
        try:
            entry[1], entry[2] = float(tokens[1]), float(tokens[2])
        except ValueError:
            self._error("LOWER/UPPER must be numbers")
            return
        print(f"{tokens[0]} bounds: {entry[1]:g} .. {entry[2]:g}")

    def do_fix(self, arg):
        """fix NAME -- hold a parameter at its initial value during fitting.
        'free NAME' releases it again."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: fix NAME")
            return
        entry = self._param_entry(tokens[0])
        if entry is None:
            return
        entry[3] = True
        print(f"{tokens[0]} fixed at {entry[0]:g}")

    def do_free(self, arg):
        """free NAME -- release a fixed parameter (see 'fix')."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: free NAME")
            return
        entry = self._param_entry(tokens[0])
        if entry is None:
            return
        entry[3] = False
        print(f"{tokens[0]} released")

    # --------------------------------------------------------------- settings
    def do_weight(self, arg):
        """weight [unit|proportional|modulus] [data|model] -- show or set the
        residual weighting (kind, and whether it is based on the measured
        data or the current model)."""
        tokens = _split(arg)
        if not tokens:
            print(f"weighting: {self.weight_base}-{self.weight_kind}")
            return
        if len(tokens) > 2 or tokens[0] not in WEIGHT_KINDS or (
                len(tokens) == 2 and tokens[1] not in WEIGHT_BASES):
            self._error(f"usage: weight [{'|'.join(WEIGHT_KINDS)}] "
                        f"[{'|'.join(WEIGHT_BASES)}]")
            return
        self.weight_kind = tokens[0]
        if len(tokens) == 2:
            self.weight_base = tokens[1]
        print(f"weighting: {self.weight_base}-{self.weight_kind}")

    def do_method(self, arg):
        """method [trf|dogbox|lm] -- show or set the least_squares method
        (lm ignores bounds)."""
        tokens = _split(arg)
        if not tokens:
            print(f"method: {self.method}")
            return
        if tokens[0] not in METHODS:
            self._error(f"method must be one of {', '.join(METHODS)}")
            return
        self.method = tokens[0]
        print(f"method: {self.method}")

    def do_maxfev(self, arg):
        """maxfev [N] -- show or set the maximum number of fit iterations."""
        tokens = _split(arg)
        if not tokens:
            print(f"maxfev: {self.maxfev}")
            return
        try:
            self.maxfev = int(tokens[0])
        except ValueError:
            self._error("N must be an integer")
            return
        print(f"maxfev: {self.maxfev}")

    def do_range(self, arg):
        """range [FMIN FMAX] -- restrict the fit to a frequency range;
        'range off' clears the restriction."""
        tokens = _split(arg)
        if not tokens:
            print("fit range: " +
                  (f"{self.fmin:g} Hz .. {self.fmax:g} Hz"
                   if self.fmin is not None or self.fmax is not None
                   else "full"))
            return
        if tokens[0] == "off":
            self.fmin = self.fmax = None
            print("fit range: full")
            return
        if len(tokens) != 2:
            self._error("usage: range FMIN FMAX | off")
            return
        try:
            fmin, fmax = float(tokens[0]), float(tokens[1])
        except ValueError:
            self._error("FMIN/FMAX must be numbers")
            return
        if not 0 < fmin < fmax:
            self._error("need 0 < FMIN < FMAX")
            return
        self.fmin, self.fmax = fmin, fmax
        print(f"fit range: {fmin:g} Hz .. {fmax:g} Hz")

    # ---------------------------------------------------------------- fitting
    def do_fit(self, arg):
        """fit -- fit the loaded circuit to the current data set and print
        the parameter values with 1-sigma uncertainties."""
        if not (self._need_data() and self._need_circuit()):
            return
        freq, Z_exp = self._current_data()
        mask = np.ones(freq.shape, dtype=bool)
        if self.fmin is not None:
            mask &= freq >= self.fmin
        if self.fmax is not None:
            mask &= freq <= self.fmax
        if mask.sum() < 3:
            self._error("fewer than 3 data points in the selected range")
            return
        if not np.all(mask):
            print(f"restricting to {mask.sum()} of {freq.size} points")
            freq, Z_exp = freq[mask], Z_exp[mask]

        names = self.param_names
        p0 = [self.param_state[n][0] for n in names]
        lower = [self.param_state[n][1] for n in names]
        upper = [self.param_state[n][2] for n in names]
        fixed = [bool(self.param_state[n][3]) for n in names]
        n_free = sum(1 for f in fixed if not f)
        if 2 * freq.size <= n_free:
            self._error(f"not enough data ({freq.size} points) for "
                        f"{n_free} free parameters")
            return

        node = self.node

        def model_func(f, *params):
            return node.impedance(f, dict(zip(names, params)))

        config = FitConfig(method=self.method, max_nfev=self.maxfev,
                           weight=WeightSpec(self.weight_kind,
                                             self.weight_base))
        try:
            result = fit_impedance(freq, Z_exp, model_func, names,
                                   p0, lower, upper, fixed=fixed,
                                   config=config)
        except Exception as exc:
            self._error(f"fit failed: {exc}")
            return
        self.result = result
        self._fit_data = (self.current_name, freq, Z_exp)
        self._overlay = (freq, result.Z_fit, "Fitted")
        print(self._report_text())
        if not result.success:
            print("warning: the optimizer did not fully converge")

    def _report_text(self):
        result = self.result
        header = (f"Fit {'converged' if result.success else 'did NOT converge'}"
                  f" ({result.message}; nfev={result.nfev})\n"
                  f"Weighting: {self.weight_base}-{self.weight_kind}, "
                  f"method: {self.method}\n")
        return header + format_result_text(result.param_names, result.values,
                                           result.stderr, self.units,
                                           result.metrics)

    def do_result(self, arg):
        """result -- print the last fit result again."""
        if self.result is None:
            self._error("no fit result yet; run 'fit' first")
            return
        print(self._report_text())

    def do_apply(self, arg):
        """apply -- copy the fitted values into the initial values (useful
        for re-fitting or simulating with the result)."""
        if self.result is None:
            self._error("no fit result yet; run 'fit' first")
            return
        for name, value in zip(self.result.param_names, self.result.values):
            self.param_state[name][0] = value
        print("fitted values copied to the initial values")

    # -------------------------------------------------------------- simulation
    def do_simulate(self, arg):
        """simulate [FMIN FMAX [POINTS]] -- evaluate the circuit with the
        current parameter values (defaults: 0.01 Hz .. 1 MHz, 100 points).
        The curve becomes the plot overlay and can be saved with 'export'."""
        if not self._need_circuit():
            return
        tokens = _split(arg)
        try:
            fmin = float(tokens[0]) if len(tokens) >= 1 else 1e-2
            fmax = float(tokens[1]) if len(tokens) >= 2 else 1e6
            points = int(tokens[2]) if len(tokens) >= 3 else 100
        except ValueError:
            self._error("usage: simulate [FMIN FMAX [POINTS]]")
            return
        if not 0 < fmin < fmax or points < 2:
            self._error("need 0 < FMIN < FMAX and POINTS >= 2")
            return
        freq = np.logspace(np.log10(fmin), np.log10(fmax), points)
        params = {n: self.param_state[n][0] for n in self.param_names}
        Z_sim = self.node.impedance(freq, params)
        self._overlay = (freq, Z_sim, "Simulated")
        print(f"simulated {points} points ({fmin:g} Hz .. {fmax:g} Hz); "
              f"use 'plot' or 'export FILE' to save the curve")

    # ------------------------------------------------------------------ output
    def do_export(self, arg):
        """export FILE -- save results.  FILE ending in .yaml/.yml writes the
        human-readable fit result file; any other suffix writes the overlay
        curve (fitted or simulated) as tab-separated freq, Re(Z), Im(Z)."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: export FILE")
            return
        path = tokens[0]
        if path.lower().endswith((".yaml", ".yml")):
            if self.result is None:
                self._error("no fit result yet; run 'fit' first")
                return
            write_result_file(
                path, self.result, self.units,
                data_file=self._fit_data[0] if self._fit_data else None,
                circuit_file=self.circuit_source,
                weighting=f"{self.weight_base}-{self.weight_kind}",
                method=self.method)
            print(f"result file written to {path}")
            return
        if self._overlay is None:
            self._error("nothing to export; run 'fit' or 'simulate' first")
            return
        freq, Z, _label = self._overlay
        save_fit_curve(path, freq, Z)
        print(f"curve written to {path}")

    def do_plot(self, arg):
        """plot -- show the Nyquist/Bode plots in a window, with the last
        fit/simulation overlaid.  Close the window to continue."""
        self._figures(save_path=None)

    def do_saveplot(self, arg):
        """saveplot FILE -- save the Nyquist/Bode figure (e.g. plot.png)."""
        tokens = _split(arg)
        if len(tokens) != 1:
            self._error("usage: saveplot FILE")
            return
        self._figures(save_path=tokens[0])

    def do_residuals(self, arg):
        """residuals [FILE] -- show the fit residual plot in a window, or
        save it when FILE is given."""
        if self.result is None or self._fit_data is None:
            self._error("no fit result yet; run 'fit' first")
            return
        tokens = _split(arg)
        save_path = tokens[0] if tokens else None
        from ui.plotting import make_residual_figure
        _name, freq, Z_exp = self._fit_data
        fig = make_residual_figure(freq, Z_exp, self.result.Z_fit)
        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"residual plot written to {save_path}")
        else:
            self._show_window(fig, "Residuals")

    def _figures(self, save_path):
        if not self._need_data():
            return
        from ui.plotting import make_nyquist_bode_figure
        if self._overlay is not None:
            # the fit branch of make_nyquist_bode_figure draws only the
            # first entry: make it the data set the overlay belongs to
            data_list = [(self.current_name,
                          *self.data_sets[self.current_name])]
        else:
            data_list = [(name, freq, Z)
                         for name, (freq, Z) in self.data_sets.items()]
        fig = make_nyquist_bode_figure(data_list, current=self.current_name,
                                       fit=self._overlay)
        if save_path:
            fig.savefig(save_path, dpi=150)
            print(f"plot written to {save_path}")
        else:
            self._show_window(fig, "Nyquist / Bode")

    @staticmethod
    def _show_window(fig, title):
        import tkinter as tk
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg, NavigationToolbar2Tk)
        win = tk.Tk()
        win.title(title)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(canvas, win)
        canvas.draw()
        win.mainloop()

    # ------------------------------------------------------------------ status
    def do_status(self, arg):
        """status -- show a summary of the current session."""
        print(f"data sets : {len(self.data_sets)}"
              + (f", current: {self.current_name}"
                 if self.current_name else ""))
        print(f"circuit   : {circuit_to_expression(self.node)}"
              if self.node else "circuit   : (none loaded)")
        print(f"weighting : {self.weight_base}-{self.weight_kind}, "
              f"method: {self.method}, maxfev: {self.maxfev}")
        print("fit range : " +
              (f"{self.fmin:g} Hz .. {self.fmax:g} Hz"
               if self.fmin is not None or self.fmax is not None
               else "full"))
        print(f"fit result: {'available' if self.result else 'none'}")

    # ------------------------------------------------------------------- exit
    def do_exit(self, arg):
        """exit -- leave the shell (also: quit, Ctrl-D)."""
        print("bye")
        return True

    do_quit = do_exit

    def do_EOF(self, arg):
        print()
        return True


def main():
    try:
        ImpedanceShell().cmdloop()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
