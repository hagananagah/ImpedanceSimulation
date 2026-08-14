"""Text-style custom circuit editor.

The circuit is built interactively: element buttons append elements to the
current group, the Series/Parallel buttons select how the next element is
connected, and "(" / ")" open/close a sub-circuit group.  The current circuit
expression and its parameter table are shown below the toolbar.
"""

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Dict, Optional, Tuple

from core import (CircuitElement, CircuitNode, Connection, ElementType)

from .param_table import ParamTable, ParamState

ELEMENT_BUTTONS = [
    ("R", ElementType.RESISTOR),
    ("C", ElementType.CAPACITOR),
    ("L", ElementType.INDUCTOR),
    ("Q", ElementType.CPE),
    ("W", ElementType.WARBURG),
    ("WF", ElementType.WARBURG_FINITE),
]


class CircuitTextEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None):
        super().__init__(parent, relief=tk.GROOVE, bd=2)
        self.on_update_callback = on_update_callback
        self.version = 0  # bumped on every mutation, used for tab sync

        self.root_node = CircuitNode()
        self.node_stack = [self.root_node]
        self._pending_connection: Optional[Connection] = None

        self._create_widgets()
        self._refresh()

    # ------------------------------------------------------------------ widgets
    def _create_widgets(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(toolbar, text="Element:").pack(side=tk.LEFT, padx=2)
        for label, elem_type in ELEMENT_BUTTONS:
            ttk.Button(toolbar, text=label, width=3,
                       command=lambda t=elem_type: self.add_element(t)
                       ).pack(side=tk.LEFT, padx=1)

        toolbar2 = ttk.Frame(self)
        toolbar2.pack(fill=tk.X, padx=5, pady=2)

        ttk.Label(toolbar2, text="Next conn:").pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar2, text="Series (-)",
                   command=lambda: self.set_pending(Connection.SERIES)
                   ).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar2, text="Parallel (||)",
                   command=lambda: self.set_pending(Connection.PARALLEL)
                   ).pack(side=tk.LEFT, padx=2)

        ttk.Label(toolbar2, text="Group:").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Button(toolbar2, text=" ( ", width=3,
                   command=self.start_group).pack(side=tk.LEFT, padx=1)
        ttk.Button(toolbar2, text=" ) ", width=3,
                   command=self.end_group).pack(side=tk.LEFT, padx=1)

        ttk.Button(toolbar2, text="Clear",
                   command=self.clear_circuit).pack(side=tk.LEFT, padx=(8, 2))

        self.display = tk.Text(self, height=4, wrap=tk.WORD,
                               font=("Courier", 10))
        self.display.pack(fill=tk.X, padx=5, pady=5)
        self.display.config(state=tk.DISABLED)

        self.status_label = ttk.Label(self, text="", foreground="blue")
        self.status_label.pack(anchor=tk.W, padx=5, pady=2)

        table_frame = ttk.LabelFrame(self, text="Element parameters")
        table_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.param_table = ParamTable(table_frame)
        self.param_table.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ editing
    @property
    def current_node(self) -> CircuitNode:
        return self.node_stack[-1]

    def _unique_name(self, base: str) -> str:
        existing = set(self.root_node.element_names())
        count = 1
        while f"{base}{count}" in existing:
            count += 1
        return f"{base}{count}"

    def add_element(self, elem_type: ElementType):
        name = self._unique_name(elem_type.value)
        elem = CircuitElement(elem_type, name)
        node = self.current_node
        try:
            if node.children:
                conn = self._pending_connection or Connection.SERIES
                node.add(elem, conn)
            else:
                node.add(elem)
        except ValueError as exc:
            messagebox.showerror("Error", str(exc), parent=self)
            return
        self._pending_connection = None
        self._refresh()

    def set_pending(self, conn: Connection):
        self._pending_connection = conn
        self._update_status()

    def start_group(self):
        sub = CircuitNode()
        node = self.current_node
        try:
            if node.children:
                conn = self._pending_connection or Connection.SERIES
                node.add(sub, conn)
            else:
                node.add(sub)
        except ValueError as exc:
            messagebox.showerror("Error", str(exc), parent=self)
            return
        self._pending_connection = None
        self.node_stack.append(sub)
        self._refresh()

    def end_group(self):
        if len(self.node_stack) > 1:
            self.node_stack.pop()
        else:
            messagebox.showwarning("Warning", "Already at the root group.",
                                   parent=self)
        self._refresh()

    def clear_circuit(self):
        self.root_node = CircuitNode()
        self.node_stack = [self.root_node]
        self._pending_connection = None
        self._refresh()

    # ------------------------------------------------------------------ state
    def get_circuit(self) -> Tuple[CircuitNode, ParamState]:
        """The current circuit tree and parameter state."""
        return self.root_node, self.param_table.get_state()

    def set_circuit(self, node: CircuitNode, param_state: ParamState = None):
        self.root_node = node
        self.node_stack = [self.root_node]
        self._pending_connection = None
        self._refresh()
        if param_state:
            self.param_table.set_state(param_state)

    def is_empty(self) -> bool:
        return self.root_node.is_empty

    # ------------------------------------------------------------------ display
    def _refresh(self):
        self._update_display()
        self._update_status()
        rows = [(name, default, lo, hi, False, unit)
                for name, default, (lo, hi), unit
                in self.root_node.parameter_table()]
        self.param_table.set_rows(rows)
        self.version += 1
        if self.on_update_callback:
            self.on_update_callback()

    def _update_display(self):
        s = self.root_node.to_string()
        self.display.config(state=tk.NORMAL)
        self.display.delete(1.0, tk.END)
        self.display.insert(1.0, s if s else "(empty circuit)")
        self.display.config(state=tk.DISABLED)

    def _update_status(self):
        level = len(self.node_stack) - 1
        where = "root group" if level == 0 else f"sub-circuit level {level}"
        pending = ""
        if self._pending_connection is not None:
            pending = (f", next connection: "
                       f"{'series' if self._pending_connection == Connection.SERIES else 'parallel'}")
        self.status_label.config(text=f"Current level: {where}{pending}")
