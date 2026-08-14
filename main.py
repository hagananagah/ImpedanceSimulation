#!/usr/bin/env python
"""Impedance Simulation - command line entry point.

Without arguments an interactive shell is started (load/fit/plot/help/...):

    python main.py

Examples
--------
Fit the classic model to a data file and show the plots:

    python main.py --file data.txt --plot

Fit a custom circuit from a template file (a bare name is resolved in
src/circuit), fix one parameter, save all outputs:

    python main.py --file data.txt --circuit my_circuit.ckt \
        --param R1_R=25 --fix R1_R --weight modulus --save-plot fit.png \
        --export fit_curve.txt --output report.txt --result result.yaml

Print an ASCII diagram of a circuit template:

    python main.py --circuit classic --draw

Simulate a model over a frequency range (no data file needed):

    python main.py --model classic --simulate --fmin 1e-1 --fmax 1e6 \
        --param R_s=30 --save-plot sim.png

The GUI is started with ``python gui.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ui.cli import main

if __name__ == "__main__":
    sys.exit(main())
