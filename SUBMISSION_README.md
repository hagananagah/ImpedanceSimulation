# Online Resource 1: ImpedanceSimulation v1.0

## Associated manuscript

**Title:** Application of In-situ Electrochemical Impedance Spectroscopy to
Non-destructive Diagnosis of Grain-Boundary Degradation: A Case Study of
CsPbIBr2 Perovskites Using an Extended Equivalent Circuit Model

**Journal:** Applied Physics A

**Authors:** Ziyi Xu, Cuiping Xu, Yu He, Peiqi Ji, Qirui He, Yawen Xu,
Chanfei Wang, Hongling Cai, and Xiaoshan Wu

**Affiliation:** National Laboratory of Solid State Microstructures & Department
of Physics, Nanjing University, Nanjing 210093, China

**Corresponding author:** Xiaoshan Wu, xswu@nju.edu.cn

## Contents

This archive contains the Python source code used for equivalent-circuit
simulation and fitting, predefined circuit files, an example configuration,
launcher scripts, dependency information, and automated tests. The main
software documentation and usage instructions are provided in `README.md`.

The Extended model is implemented by `src/circuit/extended.ckt` using the
topology:
`W + Rs + (Qg || (Rct + (Qmu || (Rrec + (Rgb || Qgb)))))`.

The code implements resistor, capacitor, constant-phase, semi-infinite
Warburg, and finite-length Warburg elements; series/parallel circuit parsing;
weighted least-squares fitting; uncertainty estimates; and Nyquist/Bode output.

## Environment

- Python 3.9 or later
- Dependencies listed in `requirements.txt`

Install the dependencies and run the tests with:

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Data availability

Measurement data are not included in this code archive. The data supporting
the findings of the associated manuscript are available from the corresponding
author upon reasonable request.

## Version

Online Resource 1, version 1.0, prepared for manuscript submission.

The 22 Python source files were syntax-checked before packaging. The Extended
model implementation was also checked numerically against the circuit
topology at three frequencies. The full automated test suite was not run in
the packaging environment because PyYAML was unavailable and the optional
regression dataset is not included in this archive.
