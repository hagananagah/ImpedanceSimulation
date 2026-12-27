"""Impedance Simulation - command line interface.

Usually invoked through the thin ``main.py`` entry point at the project
root; see ``python main.py --help``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from core import (CUSTOM_MODEL_KEY, FitConfig, PREDEFINED_MODELS, WeightSpec,
                  circuit_to_expression, fit_impedance, format_result_text,
                  load_circuit_file, load_impedance_data, render_circuit,
                  resolve_circuit_path, save_fit_curve, write_result_file,
                  DEFAULT_CIRCUIT_DIR)

from .parameter_names import resolve_parameter_mapping, resolve_parameter_name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Impedance spectrum fitting and simulation (CLI).")
    p.add_argument("--file", metavar="PATH",
                   help="impedance data file (3 or 5 columns: "
                        "freq, Re(Z), Im(Z), ...)")
    p.add_argument("--model", choices=sorted(PREDEFINED_MODELS),
                   default="classic",
                   help="predefined model to use (default: classic)")
    p.add_argument("--circuit", metavar="NAME_OR_PATH",
                   help="custom circuit template (.ckt file); a bare name "
                        f"is resolved inside {DEFAULT_CIRCUIT_DIR}. "
                        "Overrides --model")
    p.add_argument("--draw", action="store_true",
                   help="print an ASCII diagram of the circuit and exit "
                        "(combinable with the other actions)")
    p.add_argument("--param", action="append", default=[],
                   metavar="NAME=VALUE",
                   help="override an initial parameter value (repeatable); "
                        "legacy C_g/C_mu/C_gb/R_gb/n_gb aliases are accepted "
                        "when the corresponding new parameter exists")
    p.add_argument("--bounds", action="append", default=[],
                   metavar="NAME=LOW,HIGH",
                   help="override parameter fit bounds (repeatable)")
    p.add_argument("--fix", action="append", default=[],
                   metavar="NAME",
                   help="fix a parameter at its initial value (repeatable)")
    p.add_argument("--weight", choices=["unit", "proportional", "modulus"],
                   default="modulus",
                   help="residual weighting kind (default: modulus)")
    p.add_argument("--weight-base", choices=["data", "model"],
                   default="data", dest="weight_base",
                   help="weighting base: measured data or current model "
                        "(default: data)")
    p.add_argument("--method", choices=["trf", "dogbox", "lm"],
                   default="trf", help="least_squares method (default: trf; "
                                       "lm ignores bounds)")
    p.add_argument("--maxfev", type=int, default=10000,
                   help="maximum number of function evaluations "
                        "(default: 10000)")
    p.add_argument("--fmin", type=float, default=None,
                   help="minimum frequency: restricts the fit range, or sets "
                        "the simulation range (with --simulate)")
    p.add_argument("--fmax", type=float, default=None,
                   help="maximum frequency (see --fmin)")
    p.add_argument("--points", type=int, default=100,
                   help="number of log-spaced simulation frequencies "
                        "(default: 100, only with --simulate)")
    p.add_argument("--simulate", action="store_true",
                   help="simulate the model instead of fitting; needs no "
                        "--file")
    p.add_argument("--plot", action="store_true",
                   help="show the Nyquist/Bode plots in a window")
    p.add_argument("--save-plot", metavar="PATH",
                   help="save the Nyquist/Bode figure to a file (e.g. .png)")
    p.add_argument("--residuals", action="store_true",
                   help="also show/save the residual plot (fit mode only)")
    p.add_argument("--export", metavar="PATH",
                   help="save the fitted/simulated curve as tab-separated "
                        "freq, Re(Z), Im(Z)")
    p.add_argument("--output", metavar="PATH",
                   help="save the plain-text fit report to a file")
    p.add_argument("--result", metavar="PATH",
                   help="save the fit result as a human-readable YAML file")
    return p


def parse_key_value_pairs(items, what, converter):
    """Parse repeatable NAME=... options into a dict."""
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"invalid {what} '{item}', expected NAME=VALUE")
        name, raw = item.split("=", 1)
        try:
            out[name.strip()] = converter(raw.strip())
        except ValueError:
            raise ValueError(f"invalid {what} '{item}': cannot parse the "
                             f"value") from None
    return out


def _load_model(args):
    """Return (model_func, param_names, units, param_state, source_desc,
    circuit_node_or_None)."""
    if args.circuit:
        path = resolve_circuit_path(args.circuit)
        node, param_state = load_circuit_file(path)
        table = node.parameter_table()
        param_names = [row[0] for row in table]
        units = [row[3] for row in table]

        def model_func(f, *params, _node=node, _names=param_names):
            return _node.impedance(f, dict(zip(_names, params)))

        return model_func, param_names, units, param_state, str(path), node

    model = PREDEFINED_MODELS[args.model]
    param_names = list(model.param_names)
    units = list(model.units)
    param_state = {name: (d, b[0], b[1], False)
                   for name, d, b in zip(model.param_names, model.defaults,
                                         model.bounds)}
    return model.func, param_names, units, param_state, args.model, None


def _apply_overrides(param_names, param_state, args):
    overrides = resolve_parameter_mapping(
        parse_key_value_pairs(args.param, "parameter", float),
        param_state, "parameter")
    bound_overrides = resolve_parameter_mapping(
        parse_key_value_pairs(
            args.bounds, "bounds",
            lambda s: tuple(float(x) for x in s.split(","))),
        param_state, "bounds")
    state = {name: list(v) for name, v in param_state.items()}
    for name, value in overrides.items():
        if name not in state:
            raise ValueError(f"unknown parameter '{name}' "
                             f"(available: {', '.join(param_names)})")
        state[name][0] = value
    for name, bounds in bound_overrides.items():
        if name not in state:
            raise ValueError(f"unknown parameter '{name}'")
        if len(bounds) != 2:
            raise ValueError(f"bounds for '{name}' must be LOW,HIGH")
        state[name][1], state[name][2] = bounds
    for raw_name in args.fix:
        name = resolve_parameter_name(raw_name, state)
        if name not in state:
            raise ValueError(f"unknown parameter '{name}'")
        state[name][3] = True
    p0 = [state[n][0] for n in param_names]
    lower = [state[n][1] for n in param_names]
    upper = [state[n][2] for n in param_names]
    fixed = [bool(state[n][3]) for n in param_names]
    return p0, lower, upper, fixed


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        # no arguments: enter the interactive shell (load/fit/plot/help/...)
        from .shell import main as shell_main
        return shell_main()
    args = build_parser().parse_args(argv)

    # ---------------------------------------------------------------- model
    try:
        model_func, param_names, units, param_state, source, node = \
            _load_model(args)
        p0, lower, upper, fixed = _apply_overrides(param_names, param_state,
                                                   args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.draw:
        if node is not None:
            print(f"Circuit: {circuit_to_expression(node)}\n")
            print(render_circuit(node))
        else:
            # predefined model: render the bundled default circuit if present
            try:
                default_path = resolve_circuit_path(args.model)
                default_node, _ = load_circuit_file(default_path)
                print(f"Circuit: {circuit_to_expression(default_node)}\n")
                print(render_circuit(default_node))
            except FileNotFoundError:
                print(f"Model '{args.model}': no circuit diagram available.")

    # ------------------------------------------------------------- simulate
    if args.simulate:
        fmin = args.fmin if args.fmin is not None else 1e-2
        fmax = args.fmax if args.fmax is not None else 1e6
        if not (0 < fmin < fmax):
            print("error: need 0 < fmin < fmax for simulation",
                  file=sys.stderr)
            return 2
        freq = np.logspace(np.log10(fmin), np.log10(fmax), args.points)
        try:
            Z_sim = np.asarray(model_func(freq, *p0), dtype=complex)
        except Exception as exc:
            print(f"error: simulation failed: {exc}", file=sys.stderr)
            return 1
        print(f"Simulated '{source}' at {freq.size} points "
              f"({fmin:g} Hz .. {fmax:g} Hz).")
        if args.export:
            save_fit_curve(args.export, freq, Z_sim)
            print(f"Curve written to {args.export}")
        _render([(source, freq, Z_sim)], current=source, fit=None,
                residual_fig=None, args=args)
        return 0

    if args.draw and not args.file:
        return 0  # pure --draw invocation

    # ------------------------------------------------------------------ fit
    if not args.file:
        print("error: --file is required unless --simulate or --draw is "
              "given", file=sys.stderr)
        return 2
    try:
        freq, Z_exp = load_impedance_data(args.file)
    except (OSError, ValueError) as exc:
        print(f"error: cannot load data: {exc}", file=sys.stderr)
        return 1

    mask = np.ones(freq.shape, dtype=bool)
    if args.fmin is not None:
        mask &= freq >= args.fmin
    if args.fmax is not None:
        mask &= freq <= args.fmax
    if not np.all(mask):
        if mask.sum() < 3:
            print("error: fewer than 3 data points in the selected "
                  "frequency range", file=sys.stderr)
            return 2
        print(f"Restricting fit to {mask.sum()} of {freq.size} points "
              f"({freq[mask].min():g} Hz .. {freq[mask].max():g} Hz).")
        freq, Z_exp = freq[mask], Z_exp[mask]

    n_free = sum(1 for f in fixed if not f)
    if 2 * freq.size <= n_free:
        print(f"error: not enough data ({freq.size} points) for "
              f"{n_free} free parameters", file=sys.stderr)
        return 2

    config = FitConfig(method=args.method, max_nfev=args.maxfev,
                       weight=WeightSpec(args.weight, args.weight_base))
    try:
        result = fit_impedance(freq, Z_exp, model_func, param_names,
                               p0, lower, upper, fixed=fixed, config=config)
    except Exception as exc:
        print(f"error: fit failed: {exc}", file=sys.stderr)
        return 1

    report = format_result_text(result.param_names, result.values,
                                result.stderr, units, result.metrics)
    header = (f"Fit {'converged' if result.success else 'did NOT fully converge'}"
              f" ({result.message}; nfev={result.nfev})\n"
              f"Weighting: {config.weight.label}, method: {config.method}\n")
    print(header + report)
    if args.output:
        Path(args.output).write_text(header + report, encoding="utf-8")
        print(f"Report written to {args.output}")
    if args.result:
        write_result_file(
            args.result, result, units, data_file=args.file,
            model=None if node is not None else args.model,
            circuit_file=source if node is not None else None,
            weighting=config.weight.label, method=config.method)
        print(f"Result file written to {args.result}")
    if args.export:
        save_fit_curve(args.export, freq, result.Z_fit)
        print(f"Fitted curve written to {args.export}")

    name = Path(args.file).name
    residual_fig = None
    if args.residuals:
        from ui.plotting import make_residual_figure
        residual_fig = make_residual_figure(freq, Z_exp, result.Z_fit)
    _render([(name, freq, Z_exp)], current=name,
            fit=(freq, result.Z_fit, "Fitted"),
            residual_fig=residual_fig, args=args)
    return 0 if result.success else 1


def _render(data_sets, current, fit, residual_fig, args):
    """Show and/or save the figures, choosing the backend appropriately."""
    if not (args.plot or args.save_plot or args.residuals):
        return
    if not args.plot:
        import matplotlib
        matplotlib.use("Agg")  # headless: only writing files
    from ui.plotting import make_nyquist_bode_figure

    fig = make_nyquist_bode_figure(data_sets, current=current, fit=fit)
    if args.save_plot:
        fig.savefig(args.save_plot, dpi=150)
        print(f"Plot written to {args.save_plot}")
    if args.residuals and residual_fig is not None and args.save_plot:
        path = Path(args.save_plot)
        res_path = str(path.with_name(path.stem + "_residuals" + path.suffix))
        residual_fig.savefig(res_path, dpi=150)
        print(f"Residual plot written to {res_path}")
    if args.plot:
        import tkinter as tk
        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg, NavigationToolbar2Tk)
        for f, title in ([(fig, "Nyquist / Bode")] +
                         ([(residual_fig, "Residuals")]
                          if residual_fig is not None else [])):
            win = tk.Tk()
            win.title(title)
            canvas = FigureCanvasTkAgg(f, master=win)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            NavigationToolbar2Tk(canvas, win)
            canvas.draw()
        tk.mainloop()


if __name__ == "__main__":
    sys.exit(main())
