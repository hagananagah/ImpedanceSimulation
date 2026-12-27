# Impedance spectra and pointwise gain correction

**In Situ Impedance Analysis of Photoinduced Degradation in CsPbIBr2 Solar Cells Using an Extended Equivalent Circuit Model**

The files here reproduce the processing flags and the gain correction described in Section S2 of the Supplementary Information. We provide the measured complex impedance, the historical inputs used for the gain calculation, and the impedance values used for analysis.

## Reproduce the correction

Run the following commands from the repository root with Python 3.9 or later. The script uses only the Python standard library and works offline.

```sh
python paper_data/apply_correction.py --check-batches
python paper_data/apply_correction.py --output reproduced.csv
```

From inside this folder, run `python apply_correction.py --check-batches`. With no options the script checks the flags, gains and impedance values without writing files. The optional output path must be a new file.

The check should identify A1–A6 and B2–B5, with 220 points corrected and 1,072 unchanged. The largest relative change in corrected impedance magnitude when omitting one historical batch at a time is 4.86%.

## Read the data

All CSV files are UTF-8 encoded. Join the three point tables on `scan` and `frequency_Hz`. Together they contain the columns of `data/Impedance_points.csv` in Online Resource 2. Each of the 17 spectra has 76 points from 316.4 kHz to 0.1778 Hz.

| File | Contents |
| --- | --- |
| [spectra.csv](spectra.csv) | One row per spectrum. A1–A6 and B1–B5 correspond to the two CsPbIBr₂ cells. Br1–Br6 correspond to the CsPbBr₃ reference. `EIS_elapsed_min` is time in minutes from the first EIS acquisition of each series. `bias_V` and `ac_amplitude_V` are the DC bias and AC excitation amplitude in volts. |
| [measured_impedance.csv](measured_impedance.csv) | Measured real and imaginary components in ohms. The imaginary component is signed. Plot −Im(Z) against Re(Z) for the Nyquist representation. |
| [processing_flags.csv](processing_flags.csv) | `gain_correction = 1` marks a point to which the gain is applied. `include_in_restricted_fit = 1` marks a measured point retained in the restricted fit. |
| [corrected_impedance.csv](corrected_impedance.csv) | Dimensionless `gain` and the real and imaginary components used for analysis in ohms. Where the gain is 1, the measured values are retained. |
| [historical_gain_inputs.csv](historical_gain_inputs.csv) | Current amplitude in amperes and natural logarithm of relative gain at each of 22 frequencies for 20 historical spectra. H01–H20 identify spectra and G01–G06 identify batches. |
| [si/low_frequency_points.csv](si/low_frequency_points.csv) | Three additional measured points per A and B spectrum for the 0.1 Hz sensitivity test in Fig. S3-2. Append the 0.1468, 0.1212 and 0.1 Hz rows to the corresponding 76 points for that test only. |

For the statistical comparisons in Tables S3 and S4, use the measured impedance values. The full selection uses all 76 measurements per spectrum. The restricted selection uses the rows marked for inclusion, giving 54 points for A1–A6 and B2–B5 and 76 for B1 and Br1–Br6.

## How the script works

1. In descending frequency order from 30 to 3 kHz, the script checks for at least two consecutive decreases in Re(Z). Each decrease must exceed both 0.2 Ω and 0.05% of the preceding magnitude. The total decrease must exceed both 2 Ω and 0.5% of the magnitude at the start of the run.
2. For spectra meeting this criterion, the script applies the gain at the 22 frequencies from 1.709 to 99.61 kHz. At each frequency it calculates the current amplitude `I = 0.020 / abs(Z)` using the measured impedance in ohms.
3. Each historical spectrum supplies a current amplitude `I_h` and a log gain `d_h` at the same frequency. Relative to 1465 Hz, `d_h` is the measured change in log magnitude minus the change predicted from phase using the Bode gain–phase relation. The script starts from these tabulated historical inputs. Section S2 describes their derivation.
4. The weight is `w_h = exp(-0.5 * (ln(I / I_h) / ln(1.2))**2)`. The relative gain is `G = exp(sum(w_h * d_h) / sum(w_h))`. Dividing both impedance components by the same positive gain preserves the phase.
5. The script compares the computed flags with the archived flags and checks the computed gains and components against the archived results using relative and absolute tolerances of 1e-12. The optional batch check repeats the calculation six times, each time leaving out a different batch.

The script covers the gain correction and batch sensitivity check. Circuit fits and other numerical results are tabulated separately in Online Resource 2.
