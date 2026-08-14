#!/usr/bin/env python
"""GUI entry point: python gui.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ui.app import main

if __name__ == "__main__":
    main()
