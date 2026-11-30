# Impedance Simulation

EIS (electrochemical impedance spectroscopy) fitting and simulation tool,
refactored from a single-file script into a UI-independent core with two
entry points (CLI and GUI).

## Layout

```
├── main.py            # CLI entry point (no args -> interactive shell)
├── gui.py             # GUI entry point (tkinter)
├── setup.bat / setup.sh   # create .venv and install requirements.txt
├── cli.bat / cli.sh       # terminal launcher
├── gui.bat / gui.sh       # GUI launcher
├── requirements.txt
├── src/
│   ├── core/          # UI-independent logic (no GUI/framework imports)
│   │   ├── elements.py    # element impedances: R, C, L, CPE(Q), W, WF
│   │   ├── circuit.py     # ordered series/parallel circuit tree
│   │   ├── circuitio.py   # human-editable .ckt circuit template files
│   │   ├── ascii.py       # terminal (ASCII art) circuit renderer
│   │   ├── netlist.py     # series-parallel reduction from a wire netlist
│   │   ├── models.py      # predefined models + quick-fit presets
│   │   ├── dataio.py      # spectrum files, text report, YAML result files
│   │   └── fitting.py     # least_squares driver, weighting, covariance
│   ├── ui/
│   │   ├── cli.py         # argparse one-shot CLI (behind main.py)
│   │   ├── shell.py       # interactive terminal shell (no-arg main.py)
│   │   ├── app.py         # tkinter main window (behind gui.py)
│   │   ├── param_table.py # shared parameter table widget
│   │   ├── text_editor.py # text circuit editor
│   │   ├── graph_editor.py# graphical circuit editor (canvas + wiring)
│   │   └── plotting.py    # shared Nyquist/Bode + residual figures
│   └── circuit/       # default circuit templates (.ckt)
│       ├── classic.ckt
│       └── extended.ckt
├── tests/             # unit + regression tests (unittest, no deps)
├── tmp/               # scratch files
├── dataset/           # example spectrum + reference fit (not in git)
└── old/               # legacy single-file version (not in git)
```

## Environment

Easiest: run the setup script, which creates a local `.venv` virtual
environment in this folder and installs everything from
`requirements.txt`:

```
setup.bat        (Windows)
./setup.sh       (Git Bash / Linux / macOS)
```

Then start the program with the launcher scripts:

```
cli.bat          (Windows)  ./cli.sh   (elsewhere)  -> terminal
gui.bat          (Windows)  ./gui.sh   (elsewhere)  -> GUI
```

A conda environment works too (`conda create -n ImpedanceSimulation
python numpy scipy matplotlib pyyaml`); invoke `python main.py` /
`python gui.py` with that environment active.

## CLI usage

Without arguments the CLI starts an **interactive shell** that stays
resident and waits for commands — like a small program of its own:

```
$ python main.py
impedance> load "dataset/sample.txt"     # load data (wildcards ok)
impedance> circuit classic               # load a circuit (.ckt or bare name)
impedance> params                        # show the parameter table
impedance> param Rs_R 30                 # set an initial value
impedance> fix Rs_R                      # hold a parameter during fitting
impedance> range 10 1e4                  # restrict the fit range
impedance> fit                           # run the fit
impedance> plot                          # Nyquist/Bode window
impedance> saveplot fit.png              # save the figure
impedance> export result.yaml            # human-readable fit result file
impedance> simulate 0.01 1e6 200         # simulate instead of fitting
impedance> help                          # list all commands
impedance> exit
```

Other shell commands: `list` / `use` / `drop` manage several loaded data
sets, `draw` prints the ASCII circuit diagram, `bounds` / `free`,
`weight`, `method`, `maxfev`, `apply` (fitted values -> initial values),
`result`, `residuals`, `status`.

With arguments the CLI runs one-shot and exits:

```
# fit the classic model to a data file, show plots
python main.py --file data.txt --plot

# fit a custom circuit template, override/fix parameters, save everything
python main.py --file data.txt --circuit classic \
    --param Rs_R=30 --param Rct_R=350 --fix Rs_R \
    --weight modulus --weight-base data --method trf \
    --save-plot fit.png --export fit_curve.txt \
    --output report.txt --result result.yaml

# draw the circuit diagram in the terminal
python main.py --circuit extended --draw

# simulate instead of fitting (no data file needed)
python main.py --model classic --simulate --fmin 1e-1 --fmax 1e6 \
    --param R_s=30 --save-plot sim.png
```

`--circuit` accepts a path or a bare name resolved in `src/circuit/`.
Data files have 3 (`freq Re(Z) Im(Z)`) or 5 columns (extra `|Z| phase`
ignored); header lines are skipped.

The predefined `extended` model and `src/circuit/extended.ckt` both implement
the same topology:
`W + Rs + (Qg || (Rct + (Qmu || (Rrec + (Rgb || Qgb)))))`.

## GUI usage

```
python gui.py       (or gui.bat / gui.sh)
```

Features: the plot is the main window body; a left sidebar holds everything
else — multi-file data pool, predefined models (classic / extended) or a
custom circuit built in the text or graphical editor, fit settings (method,
max iterations, weighting), and the action buttons (run fit / apply result
to initial values / export result (YAML) or fit curve (txt) / residual plot
/ circuit save / circuit load / region pre-fit / simulate). Fit results
appear in a compact strip below the plot.

**Circuit model** starts empty; choosing one of the predefined models loads
its circuit (from `src/circuit/<model>.ckt`) into the circuit editors and
shows it in the graphical editor.  Editing the circuit in an editor turns
the model into "Custom circuit", so fitting always uses what you see; if
you then pick another model or load a circuit file, you are first asked
whether to save the modified circuit.

**Load circuit** opens a `.ckt` file directly into the graphical editor
(restoring the saved canvas layout when present, otherwise auto-placed and
auto-wired), mirrors it into the text editor and raises the graphical tab,
so the circuit is immediately visible. Circuits saved from the graphical
editor keep the canvas layout. Drag a frequency range on the Bode plot for
a region pre-fit with small preset circuits.

The **text and graphical circuit editors stay in sync**: switching between
their tabs copies the circuit over (text -> graphical is auto-placed and
auto-wired; graphical -> text goes through the netlist reduction), so you
can sketch in one editor and refine in the other.

The text editor is a plain editable text field holding the circuit
expression (e.g. `R1 + (R2 || Q1)`); element types are inferred from the
name prefix (`R`, `C`, `L`, `Q`, `W`, `WF`).  It is parsed live on every
keystroke — a syntax error turns the text red and keeps the last valid
circuit — and the toolbar buttons just insert snippets at the cursor.

Graphical editor interactions:

- **wire**: click a red terminal dot, then click the second terminal
  (a dashed preview follows the cursor; `Esc` cancels);
- **move**: drag an element body or a port ring;
- **pan**: drag an empty canvas area to move the whole view;
- **zoom**: mouse wheel zooms around the cursor position;
- **rename**: double-click an element or port;
- **delete**: click an element, port or wire to select it, then
  "Delete selected".

Use **Save circuit** / **Load circuit** (at the bottom of the sidebar) to
store the custom circuit as a `.ckt` file; the default location is
`src/circuit/`.  A circuit that cannot be reduced to a series/parallel
structure between exactly two ports (e.g. unwired elements, bridge
circuits) is rejected with an explanatory message.

## Circuit template files (.ckt)

Human-editable YAML-subset files. A circuit file contains only the reusable
circuit — never measurement data or fit results:

```yaml
name: classic
description: "Rs + (Rct || Qg) + (Rrec || Qmu)"

elements:            # name -> type code: R, C, L, Q (CPE), W, WF
  Rs: R
  Rct: R
  Qg: Q
  Rrec: R
  Qmu: Q

circuit: "Rs + (Rct || Qg) + (Rrec || Qmu)"
  # '+' series, '||' parallel (binds tighter), '(...)' groups

parameters:          # optional; element defaults apply when omitted
  Rs_R: 10           # shorthand: initial value only
  Qg_Q: {value: 1.0e-8, lower: 1.0e-20, upper: 0.1}
  Qg_n: {value: 0.9, lower: 0.5, upper: 1.0, fixed: false}
```

Fit results are written to separate human-readable YAML files
(`--result`, or the GUI export dialog): data file, model/circuit reference,
settings, parameter values with 1-sigma uncertainties, and goodness-of-fit
metrics.

## Element impedance formulas

| Element | Code | Impedance |
|---|---|---|
| Resistor | R  | `R` |
| Capacitor | C | `1/(jωC)` |
| Inductor | L | `jωL` |
| CPE | Q | `1/(Q(jω)^n)` |
| Warburg (semi-infinite) | W | `σ(1-j)/√ω` |
| Warburg (finite, open) | WF | `tanh(B√(jω))/(Y0√(jω))` |

with angular frequency `ω = 2πf`. Frequencies must be strictly positive
(the legacy code added a small epsilon inside square roots instead, which
distorts the low-frequency response).

## Weighting schemes

The residual at each frequency is split into real/imag parts and scaled by
`sqrt(w)`, minimizing `Σ w·|Z_exp − Z_calc|²`:

- `unit`: w = 1
- `proportional`: w = 1/|Z|
- `modulus`: w = 1/|Z|² (default; the classic modulus weighting)

The base `|Z|` is taken from the measured data (default) or re-evaluated
from the current model (`--weight-base model`).

Reported SSR/RMSE/relative-RMSE are always **unweighted** so results stay
comparable across weighting schemes (the legacy tool labelled the
unweighted sum "WSSR"; the weighted sum is reported separately as WSSR).

Parameter uncertainties use the covariance estimate of
`scipy.optimize.curve_fit` (SVD of the Jacobian, scaled by
`s_sq = SSR_w/dof`, `dof = 2N − n_free`). The legacy code inverted `JᵀJ`
directly, which is numerically singular for typical EIS parameter scalings
(C ~ 1e-8 next to R ~ 1e3); the SVD form is robust and reproduces the
reference uncertainties of `dataset/res.txt`.

## Tests

```
python -m unittest discover -s tests -v
```

Covers element formulas, circuit tree evaluation, the .ckt file format
(round trip, precedence, error handling), the ASCII renderer, data loading,
fitting (fixed parameters, metrics), the YAML result file, and a regression
test that reproduces `dataset/res.txt` from `dataset/4 13'43 1.3D(1).txt`.

## Notes on the legacy version

The original single-file program is kept in `old/` for reference. Known
issues fixed by the refactor:

- `inv(JᵀJ)` covariance was numerically unstable (see above).
- The metric labelled "weighted SSR" was actually unweighted.
- Circuit nodes kept elements and sub-circuits in two separate lists, so
  connections could silently go out of sync; the new tree stores ordered
  children with exactly `n−1` validated connections.
- Warburg square roots contained a `+1e-12` epsilon; frequencies are now
  required to be positive instead.
- The "Special" weighting option silently fell back to unit weighting;
  removed.
- Quick-fit presets allowed negative resistances; all lower bounds are
  now 0.
- The graphical netlist reduction could series-collapse a degree-2 *port*
  node, folding the external terminal into the middle of a series chain
  and producing a wrong topology depending on (hash-randomized) set
  iteration order; port nodes are now protected.
- The plotting phase axis and Nyquist/Bode behaviour are unchanged.
