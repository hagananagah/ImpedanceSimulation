"""Shared editable parameter table widget.

Columns: name | initial value | lower bound | upper bound | fixed | unit.
Double-click a value/bound cell to edit it in place; double-click the "fixed"
column to toggle.  State is exchanged as ``{name: (value, lower, upper,
fixed)}`` dictionaries, matching the circuit template file format.
"""

import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

from .dpi import sc

ParamRow = Tuple[str, float, float, float, bool, str]  # name, value, lo, hi, fixed, unit
ParamState = Dict[str, Tuple[float, float, float, bool]]


class ParamTable(ttk.Frame):
    def __init__(self, parent, on_change=None):
        super().__init__(parent)
        self.on_change = on_change

        columns = ("value", "lower", "upper", "fix", "unit")
        self.tree = ttk.Treeview(self, columns=columns, height=6)
        self.tree.heading("#0", text="Parameter")
        self.tree.heading("value", text="Initial value")
        self.tree.heading("lower", text="Lower bound")
        self.tree.heading("upper", text="Upper bound")
        self.tree.heading("fix", text="Fixed")
        self.tree.heading("unit", text="Unit")
        self.tree.column("#0", width=sc(105))
        self.tree.column("value", width=sc(85))
        self.tree.column("lower", width=sc(85))
        self.tree.column("upper", width=sc(85))
        self.tree.column("fix", width=sc(40))
        self.tree.column("unit", width=sc(55))

        vsb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<Double-1>", self._edit_cell)
        self._rows: List[ParamRow] = []

    # ------------------------------------------------------------------ data
    def set_rows(self, rows: List[ParamRow], preserve: bool = True):
        """Replace all rows.  With ``preserve=True`` (default), parameters
        that already existed keep their current value/bounds/fixed state."""
        old_state = self.get_state(silent=True) if preserve else {}
        self._rows = list(rows)
        for item in self.tree.get_children():
            self.tree.delete(item)
        for name, value, lo, hi, fixed, unit in self._rows:
            if name in old_state:
                value, lo, hi, fixed = old_state[name]
            self.tree.insert("", "end", text=name,
                             values=(f"{value:g}", f"{lo:g}", f"{hi:g}",
                                     "yes" if fixed else "", unit))

    def names(self) -> List[str]:
        return [row[0] for row in self._rows]

    def units(self) -> List[str]:
        return [row[5] for row in self._rows]

    def get_state(self, silent: bool = False) -> ParamState:
        """Current table contents as {name: (value, lower, upper, fixed)}.

        Raises ValueError naming the offending parameter on parse errors
        unless ``silent`` is set (then unparseable rows are skipped).
        """
        state: ParamState = {}
        for item in self.tree.get_children():
            name = self.tree.item(item, "text")
            value, lo, hi, fix, _unit = self.tree.item(item, "values")
            try:
                state[name] = (float(value), float(lo), float(hi),
                               fix == "yes")
            except ValueError:
                if not silent:
                    raise ValueError(
                        f"Parameter '{name}' has a non-numeric entry.")
        return state

    def set_state(self, state: ParamState):
        """Update value/bounds/fixed of existing rows from a state dict."""
        for item in self.tree.get_children():
            name = self.tree.item(item, "text")
            if name not in state:
                continue
            value, lo, hi, fixed = state[name]
            _v, _l, _h, _f, unit = self.tree.item(item, "values")
            self.tree.item(item, values=(f"{value:g}", f"{lo:g}", f"{hi:g}",
                                         "yes" if fixed else "", unit))

    def set_values(self, values: Dict[str, float]):
        """Update only the initial values of existing rows."""
        for item in self.tree.get_children():
            name = self.tree.item(item, "text")
            if name not in values:
                continue
            _v, lo, hi, fix, unit = self.tree.item(item, "values")
            self.tree.item(item, values=(f"{values[name]:.4e}", lo, hi, fix,
                                         unit))

    # ---------------------------------------------------------------- editing
    def _edit_cell(self, event):
        selection = self.tree.selection()
        if not selection:
            return
        item = selection[0]
        col = self.tree.identify_column(event.x)
        col_index = int(col.replace("#", "")) - 1  # 0=value, 1=lower, 2=upper, 3=fix, 4=unit

        if col_index == 3:
            fix = self.tree.set(item, "fix")
            self.tree.set(item, "fix", "" if fix == "yes" else "yes")
            self._notify()
            return
        if col_index not in (0, 1, 2):
            return

        bbox = self.tree.bbox(item, column=col)
        if not bbox:
            return
        x, y, w, h = bbox
        entry = ttk.Entry(self.tree)
        entry.place(x=x, y=y, width=w, height=h)
        entry.insert(0, self.tree.set(item, col))
        entry.focus()

        def save(_ev=None):
            self.tree.set(item, col, entry.get())
            entry.destroy()
            self._notify()

        entry.bind("<Return>", save)
        entry.bind("<FocusOut>", save)

    def _notify(self):
        if self.on_change:
            self.on_change()
