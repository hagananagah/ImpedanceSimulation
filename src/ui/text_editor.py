"""Text-style custom circuit editor.

The circuit expression is edited directly as text, e.g.::

    R1 + (R2 || Q1)

``+`` connects in series, ``||`` (or ``|``) in parallel (binds tighter),
parentheses group sub-circuits.  Element types are inferred from the name
prefix: R, C, L, Q, W, WF or WS.  The text is re-parsed on every change: a
valid expression replaces the circuit and refreshes the parameter table,
while a syntax error turns the text red and keeps the last valid circuit.
The toolbar buttons simply insert snippets at the cursor position.
"""

import re
import tkinter as tk
from tkinter import ttk
from typing import Tuple

from core import (CircuitNode, Connection, ElementType,
                  circuit_to_expression, parse_expression_inferred)
from core.circuitio import CircuitFileError

from .param_table import ParamTable, ParamState

ELEMENT_BUTTONS = [
    ("R", ElementType.RESISTOR),
    ("C", ElementType.CAPACITOR),
    ("Ls (L)", ElementType.INDUCTOR),
    ("Q", ElementType.CPE),
    ("W (finite)", ElementType.WARBURG),
    ("Ws (semi-inf)", ElementType.WARBURG_SEMI_INFINITE),
    ("WF (Y0,B)", ElementType.WARBURG_FINITE),
]

HINT = ("Type the circuit, e.g. R1 + (R2 || Q1):  '+' series, '||' "
        "parallel; names start with R, C, L, Q, W, WF or WS. "
        "W uses sigma/tau_D; WS is semi-infinite; WF uses Y0/B.")

_NAME_CHARS = re.compile(r"[A-Za-z_][\w.]*")


class CircuitTextEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None):
        super().__init__(parent, relief=tk.GROOVE, bd=2)
        self.on_update_callback = on_update_callback
        self.version = 0  # bumped on every accepted change (tab sync)

        self.root_node = CircuitNode()
        self._loading = False    # programmatic text writes skip re-parsing
        self._parsed_text = ""   # the text that produced root_node

        self._create_widgets()
        self._update_status()

    # ------------------------------------------------------------------ widgets
    def _create_widgets(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=5, pady=2)

        element_row = ttk.Frame(toolbar)
        element_row.pack(fill=tk.X)
        diffusion_row = ttk.Frame(toolbar)
        diffusion_row.pack(fill=tk.X, pady=(2, 0))
        operator_row = ttk.Frame(toolbar)
        operator_row.pack(fill=tk.X, pady=(2, 0))

        ttk.Label(element_row, text="Insert:").pack(side=tk.LEFT, padx=2)
        ttk.Label(diffusion_row, text="Diffusion:").pack(side=tk.LEFT, padx=2)
        for label, elem_type in ELEMENT_BUTTONS:
            row = (diffusion_row if elem_type in (
                ElementType.WARBURG, ElementType.WARBURG_SEMI_INFINITE,
                ElementType.WARBURG_FINITE) else element_row)
            ttk.Button(row, text=label, width=max(3, len(label)),
                       command=lambda t=elem_type: self.add_element(t)
                       ).pack(side=tk.LEFT, padx=1)

        ttk.Button(operator_row, text="Series (+)",
                   command=lambda: self.set_pending(Connection.SERIES)
                   ).pack(side=tk.LEFT, padx=(8, 2))
        ttk.Button(operator_row, text="Parallel (||)",
                   command=lambda: self.set_pending(Connection.PARALLEL)
                   ).pack(side=tk.LEFT, padx=2)
        ttk.Button(operator_row, text=" ( ", width=3,
                   command=self.start_group).pack(side=tk.LEFT, padx=(8, 1))
        ttk.Button(operator_row, text=" ) ", width=3,
                   command=self.end_group).pack(side=tk.LEFT, padx=1)
        ttk.Button(operator_row, text="Clear",
                   command=self.clear_circuit).pack(side=tk.LEFT, padx=(8, 2))

        self.display = tk.Text(self, height=4, wrap=tk.WORD, undo=True,
                               font=("Courier", 10))
        self.display.pack(fill=tk.X, padx=5, pady=5)
        self.display.tag_config("error", foreground="red")
        self.display.bind("<<Modified>>", self._on_text_modified)

        self.status_label = ttk.Label(self, text="", foreground="gray40",
                                      wraplength=420, justify=tk.LEFT)
        self.status_label.pack(anchor=tk.W, padx=5, pady=2)

        table_frame = ttk.LabelFrame(self, text="Element parameters")
        table_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.param_table = ParamTable(table_frame,
                                      on_change=self._on_param_change)
        self.param_table.pack(fill=tk.BOTH, expand=True)

    def _on_param_change(self):
        """A table cell edit counts as a circuit mutation: bump the version
        for the tab sync and notify the app (dirty flag, Custom model)."""
        self.version += 1
        if self.on_update_callback:
            self.on_update_callback()

    # ------------------------------------------------------------------ editing
    def _unique_name(self, base: str) -> str:
        text = self.display.get(1.0, tk.END)
        existing = set(_NAME_CHARS.findall(text))
        count = 1
        while f"{base}{count}" in existing:
            count += 1
        return f"{base}{count}"

    def _insert(self, snippet: str, is_name: bool = False):
        """Insert a snippet at the cursor; keep names from merging."""
        if is_name:
            prev = self.display.get(f"{tk.INSERT} - 1 char", tk.INSERT)
            if prev and (prev.isalnum() or prev in "_."):
                snippet = " " + snippet
        self.display.insert(tk.INSERT, snippet)
        self.display.see(tk.INSERT)
        self.display.focus_set()
        self._reparse()  # do not wait for the <<Modified>> event

    def add_element(self, elem_type: ElementType):
        base = "Ls" if elem_type == ElementType.INDUCTOR else elem_type.value
        self._insert(self._unique_name(base), is_name=True)

    def set_pending(self, conn: Connection):
        self._insert(" + " if conn == Connection.SERIES else " || ")

    def start_group(self):
        self._insert("(")

    def end_group(self):
        self._insert(")")

    def clear_circuit(self):
        self.display.delete(1.0, tk.END)
        self._reparse()

    # ------------------------------------------------------------------ parsing
    def _on_text_modified(self, _event=None):
        self.display.edit_modified(False)
        if not self._loading:
            self._reparse()

    def _reparse(self):
        """Parse the current text; on errors paint it red and keep the last
        valid circuit (so a half-typed expression never breaks fitting)."""
        text = self.display.get(1.0, tk.END).strip()
        if text == self._parsed_text:
            # unchanged (e.g. a deferred <<Modified>> event after a
            # programmatic write); just make sure no error state lingers
            self._mark_valid()
            return
        if not text:
            self.root_node = CircuitNode()
            self._parsed_text = ""
            self._mark_valid()
            self._refresh_table()
            return
        try:
            node = parse_expression_inferred(text)
        except CircuitFileError as exc:
            self.display.tag_add("error", 1.0, tk.END)
            self.status_label.config(text=f"Syntax error: {exc}",
                                     foreground="red")
            return
        self.root_node = node
        self._parsed_text = text
        self._mark_valid()
        self._refresh_table()

    def _mark_valid(self):
        self.display.tag_remove("error", 1.0, tk.END)
        self._update_status()

    def _update_status(self):
        n = len(self.root_node.element_names())
        text = HINT if n == 0 else f"{n} elements.  {HINT}"
        self.status_label.config(text=text, foreground="gray40")

    def _refresh_table(self):
        # set_rows preserves value/bounds/fixed of surviving parameter names
        rows = [(name, default, lo, hi, False, unit)
                for name, default, (lo, hi), unit
                in self.root_node.parameter_table()]
        self.param_table.set_rows(rows)
        self.version += 1
        if self.on_update_callback:
            self.on_update_callback()

    # ------------------------------------------------------------------ state
    def get_circuit(self) -> Tuple[CircuitNode, ParamState]:
        """The last valid circuit tree and the parameter state."""
        return self.root_node, self.param_table.get_state()

    def set_circuit(self, node: CircuitNode, param_state: ParamState = None):
        self.root_node = node
        self._set_text("" if node.is_empty else circuit_to_expression(node))
        self._mark_valid()
        self._refresh_table()
        if param_state:
            self.param_table.set_state(param_state)

    def _set_text(self, s: str):
        self._loading = True
        self.display.delete(1.0, tk.END)
        if s:
            self.display.insert(1.0, s)
        self.display.edit_modified(False)
        self._parsed_text = s.strip()
        self._loading = False

    def is_empty(self) -> bool:
        return self.root_node.is_empty
