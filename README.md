# Impedance Simulation

Fit and simulate electrochemical impedance spectra with a graphical editor or a command-line interface. Both interfaces use the same circuit and fitting routines.

## Research data

The [paper guide](SUBMISSION_README.md) links the circuit, input columns and analysis settings to the associated study. The [paper_data folder](paper_data/README.md) contains the measured spectra, processing flags, historical gain inputs, corrected values and correction script.

To verify the pointwise correction and batch sensitivity calculation, run the following command from the repository root with Python 3.9 or later. This step uses only the Python standard library.

```sh
python paper_data/apply_correction.py --check-batches
```

## Installation

Install the fitting software dependencies in a Python environment, then start the graphical editor or the interactive shell.

```sh
python -m pip install -r requirements.txt
python gui.py
```

For the interactive shell, use `python main.py`. On Windows, `setup.bat` creates a virtual environment and installs the dependencies. Launch with `gui.bat` or `cli.bat`. The corresponding shell scripts are `setup.sh`, `gui.sh` and `cli.sh`.

## Circuit models

- The classic circuit is `Rs + (Rct || Qg) + (Rrec || Qmu)`.
- The extended circuit is `W + Rs + (Qg || (Rct + (Qmu || (Rrec + (Rc || Qc)))))`.

`+` denotes a series connection and `||` denotes a parallel connection. The [extended template](src/circuit/extended.ckt) and predefined extended model use the same finite diffusion element. The [classic template](src/circuit/classic.ckt) and extended template have 7 and 12 free parameters, respectively, when all parameters vary. Both templates omit the series inductor by default. Use the **Ls (L)** button in either circuit editor to add an inductor in series for analyses that include it. Its inductance is in henries.

## Impedance elements

The angular frequency is `ω = 2πf`, with positive frequency `f` in hertz.

| Element | Code | Impedance |
| --- | --- | --- |
| Resistor | R | `R` |
| Capacitor | C | `1/(jωC)` |
| Inductor | L | `jωL` |
| Constant phase element | Q | `1/(Q(jω)^n)` |
| Finite diffusion | W | `RD tanh(u)/u`, where `u = √(jω τD)` and `RD = σ √(2 τD)` |
| Semi-infinite diffusion | WS | `σ(1−j)/√ω` |
| Finite diffusion with Y0 and B | WF | `tanh(B√(jω))/(Y0√(jω))` |

For `W`, the units of `sigma` and `tau_D` are Ω·s^(−1/2) and s, respectively. The low-frequency resistance approaches `RD`. The high-frequency response approaches that of `WS`. The equivalent `WF` parameters are `B = √τD` and `Y0 = 1/(σ√2)` for positive σ.

**Compatibility.** If a saved circuit used `W` for semi-infinite diffusion, select `WS` for that element to preserve its frequency response. Check the parameter names and bounds before fitting.

## Spectrum files

Load one spectrum per text file. Each row contains frequency in Hz, Re(Z) in Ω and signed Im(Z) in Ω, separated by spaces, tabs or commas. Two optional columns for magnitude and phase are ignored. For the study CSV files, see the [single-spectrum export example](SUBMISSION_README.md#export-one-spectrum).

## CLI usage

Run `python main.py` to start the interactive shell.

```
$ python main.py
impedance> load "A1_analysis.txt"     # load data (wildcards ok)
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

Additional commands include `list` / `use` / `drop` manage several loaded data
sets, `draw` prints the ASCII circuit diagram, `bounds` / `free`,
`weight`, `method`, `maxfev`, `apply` (fitted values -> initial values),
`result`, `residuals`, `status`.

Supply command-line arguments to perform one operation and exit.

```
# fit the classic model to a data file, show plots
python main.py --file A1_analysis.txt --plot

# fit a custom circuit template, override/fix parameters, save everything
python main.py --file A1_analysis.txt --circuit classic \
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

## GUI usage

Run `python gui.py` or use the GUI launcher. The sidebar holds the data pool, circuit editors, fit settings and export controls. Drag a frequency interval on the Bode plot to run a regional pre-fit. Use the plot controls to inspect residuals and export either a YAML fit result or a text file of the fitted curve.

Choose a predefined model to load its template into both editors. Editing the model switches the selection to **Custom circuit**. Switching tabs synchronizes the editors. **Load circuit** restores the saved layout when available. **Save circuit** writes a reusable `.ckt` file.

In the text editor, type an expression such as `R1 + (R2 || Q1)`. Names start with `R`, `C`, `L`, `Q`, `W`, `WS` or `WF`. The editor keeps the last valid circuit while a syntax error is highlighted.

In the graphical editor, click two red terminals to connect them. Press Escape to cancel a wire. Drag an element or port to move it, drag empty space to pan, and use the wheel to zoom. Double-click an element or port to rename it. Select a component or wire and choose **Delete selected** to remove it. The circuit must reduce to a series-parallel network between two ports.

## Circuit template files (.ckt)

Human-editable YAML-subset files. A circuit file contains only the reusable
circuit. The following example defines a classic model.

```yaml
name: classic
description: "Rs + (Rct || Qg) + (Rrec || Qmu)"

elements:            # name -> type code: R, C, L, Q (CPE), W, WS, WF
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

## Weighting and uncertainty

The least-squares objective is `Σ w |Z_exp − Z_calc|²`. The residuals of both components are scaled by `√w`.

| Setting | Weight |
| --- | --- |
| `unit` | 1 |
| `proportional` | 1/\|Z\| |
| `modulus` (default) | 1/\|Z\|² |

The default weight base is the input spectrum. Use `--weight-base model` to evaluate the weights from the current model. SSR, RMSE and relative RMSE use unweighted residuals. WSSR reports the weighted sum of squares. Local parameter standard errors use the Jacobian and the weighted residual variance with `2N − n_free` degrees of freedom.

## Tests

```sh
python -m unittest discover -s tests -v
```

The suite checks element impedances, circuit evaluation, file formats, fitting and consistency between the finite diffusion template and the predefined model. Tests that require the optional local regression dataset are skipped when those files are absent.
