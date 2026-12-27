# Impedance data and circuit models

**In Situ Impedance Analysis of Photoinduced Degradation in CsPbIBr2 Solar Cells Using an Extended Equivalent Circuit Model**

Ziyi Xu, Cuiping Xu, Yu He, Peiqi Ji, Qirui He, Yawen Xu, Chanfei Wang, Hongling Cai, and Xiaoshan Wu

## Files for the study

- [Impedance spectra and processing](paper_data/README.md) describes the measurements, the processing flags and the gain calculation in Supplementary Section S2.
- [Measurement conditions](paper_data/spectra.csv) lists the elapsed time, DC bias and AC amplitude for each spectrum.
- [Fitting software](README.md) explains installation, model selection and the use of the circuit editors.
- [Extended circuit](src/circuit/extended.ckt) and [classic circuit](src/circuit/classic.ckt) provide editable templates.

Online Resource 1 contains the Supplementary Information. Online Resource 2 contains numerical tables, including the impedance values, fitted parameters and statistical comparisons.

## Verify the gain correction

Run this command from the repository root.

```sh
python paper_data/apply_correction.py --check-batches
```

The script uses the measured spectra and tabulated historical gain inputs. It checks the processing flags and corrected values, then repeats the calculation with one historical batch omitted at a time. The [data guide](paper_data/README.md) gives the expected results and describes each column.

## Export one spectrum

The fitting program reads one spectrum per file. The following Python example exports the 76 analysis points for A1, retaining the sign of the imaginary component. Run it from the repository root and use a new output filename.

```python
import csv
from pathlib import Path

scan = "A1"
source = Path("paper_data/corrected_impedance.csv")
with source.open(encoding="utf-8-sig", newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["scan"] == scan]
if len(rows) != 76:
    raise ValueError(f"Unexpected point count for {scan}")
with Path(f"{scan}_analysis.txt").open("x", encoding="utf-8") as out:
    for r in rows:
        print(r["frequency_Hz"], r["analysis_Re_ohm"], r["analysis_Im_ohm"], file=out)
```

Open `A1_analysis.txt` in the graphical interface or load it in the interactive shell. To export the measured spectrum, use [measured_impedance.csv](paper_data/measured_impedance.csv) with `measured_Re_ohm` and `measured_Im_ohm` and a distinct output filename.

For the comparisons in Tables S3 and S4, start with the measured values. Use all 76 points for the full selection. For the restricted selection, match [processing_flags.csv](paper_data/processing_flags.csv) by `scan` and `frequency_Hz` and retain rows with `include_in_restricted_fit = 1`.

## Configure the circuit

The extended model uses the nested circuit

```text
W + Rs + (Qg || (Rct + (Qmu || (Rrec + (Rc || Qc)))))
```

The local response is represented by `Rc` in parallel with `Qc`, a constant phase element. The finite diffusion element `W` uses `sigma` and `tau_D`. For analyses that include the effective series inductance, add `Ls` in series with the entire circuit using **Ls (L)** in the editor. The default templates omit this element.

Use the Supplementary Information for the frequency selection, parameter constraints and weighting for each analysis. The gain correction script and the fitting program run separately.
