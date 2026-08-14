"""Graphical custom circuit editor.

Elements and ports are placed on a canvas, wired up in connect mode, and the
resulting netlist is reduced to a series/parallel circuit tree by
``core.netlist.build_circuit_from_netlist``.  Element positions and wires can
be stored inside a circuit template file as an optional ``layout`` section.
"""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Tuple

from core import (CircuitElement, CircuitNode, ElementType,
                  build_circuit_from_netlist, element_terminal,
                  port_terminal, terminal_owner)
from core.netlist import LEFT, RIGHT

from .param_table import ParamTable, ParamState

ELEMENT_BUTTONS = [
    ("R", ElementType.RESISTOR),
    ("C", ElementType.CAPACITOR),
    ("L", ElementType.INDUCTOR),
    ("Q", ElementType.CPE),
    ("W", ElementType.WARBURG),
    ("WF", ElementType.WARBURG_FINITE),
]


# ---------------------------------------------------------------- canvas items
class PortElement:
    RADIUS = 8

    def __init__(self, canvas, editor, x, y, port_id=None):
        self.canvas = canvas
        self.editor = editor
        self.id = port_id or f"PORT_{id(self)}"
        self.x = x
        self.y = y
        self.draw()

    def draw(self):
        r = self.RADIUS
        self.circle = self.canvas.create_oval(
            self.x - r, self.y - r, self.x + r, self.y + r,
            fill="yellow", outline="black", width=2, tags=("port", self.id))
        self.terminal = self.canvas.create_oval(
            self.x - 3, self.y - 3, self.x + 3, self.y + 3,
            fill="red", outline="black",
            tags=("terminal", port_terminal(self.id)))
        self.text = self.canvas.create_text(
            self.x, self.y - r - 5, text=self.id,
            font=("Arial", 8), tags=("port_text", self.id))
        self.canvas.tag_bind(self.circle, "<Double-1>", self.on_double_click)
        self.canvas.tag_bind(self.text, "<Double-1>", self.on_double_click)

    def on_double_click(self, _event):
        new_name = simpledialog.askstring(
            "Rename port", "New name:", initialvalue=self.id, parent=self.canvas)
        if new_name and new_name.strip() and new_name.strip() != self.id:
            self.editor.rename_port(self.id, new_name.strip())

    def rename(self, new_id):
        old_id = self.id
        self.id = new_id
        for item in (self.circle, self.text):
            self.canvas.dtag(item, old_id)
            self.canvas.addtag_withtag(new_id, item)
        self.canvas.itemconfig(self.text, text=new_id)
        self.canvas.dtag(self.terminal, port_terminal(old_id))
        self.canvas.addtag_withtag(port_terminal(new_id), self.terminal)

    def move_to(self, x, y):
        dx, dy = x - self.x, y - self.y
        self.x, self.y = x, y
        for item in (self.circle, self.terminal, self.text):
            self.canvas.move(item, dx, dy)

    def delete(self):
        for item in (self.circle, self.terminal, self.text):
            self.canvas.delete(item)


class CanvasElement:
    WIDTH = 60
    HEIGHT = 30

    def __init__(self, canvas, editor, circuit_elem, x, y):
        self.canvas = canvas
        self.editor = editor
        self.circuit_elem = circuit_elem
        self.id = circuit_elem.name
        self.x = x
        self.y = y
        self.draw()

    def draw(self):
        w, h = self.WIDTH // 2, self.HEIGHT // 2
        self.rect = self.canvas.create_rectangle(
            self.x - w, self.y - h, self.x + w, self.y + h,
            fill="lightblue", outline="black", width=2,
            tags=("element", self.id))
        self.label = self.canvas.create_text(
            self.x, self.y, text=self.circuit_elem.type.value,
            font=("Arial", 12, "bold"), tags=("element", self.id))
        self.name_text = self.canvas.create_text(
            self.x, self.y - h - 8, text=self.id,
            font=("Arial", 8), tags=("element_name", self.id))
        r = 4
        self.term_left = self.canvas.create_oval(
            self.x - w - r, self.y - r, self.x - w + r, self.y + r,
            fill="red", outline="black",
            tags=("terminal", element_terminal(self.id, LEFT)))
        self.term_right = self.canvas.create_oval(
            self.x + w - r, self.y - r, self.x + w + r, self.y + r,
            fill="red", outline="black",
            tags=("terminal", element_terminal(self.id, RIGHT)))
        self.canvas.tag_bind(self.rect, "<Double-1>", self.on_double_click)
        self.canvas.tag_bind(self.name_text, "<Double-1>", self.on_double_click)

    def on_double_click(self, _event):
        new_name = simpledialog.askstring(
            "Rename element", "New name:", initialvalue=self.id,
            parent=self.canvas)
        if new_name and new_name.strip() and new_name.strip() != self.id:
            self.editor.rename_element(self.id, new_name.strip())

    def rename(self, new_id):
        old_id = self.id
        self.id = new_id
        self.circuit_elem.name = new_id
        for item in (self.rect, self.label, self.name_text):
            self.canvas.dtag(item, old_id)
            self.canvas.addtag_withtag(new_id, item)
        self.canvas.itemconfig(self.name_text, text=new_id)
        self.canvas.dtag(self.term_left, element_terminal(old_id, LEFT))
        self.canvas.addtag_withtag(element_terminal(new_id, LEFT),
                                   self.term_left)
        self.canvas.dtag(self.term_right, element_terminal(old_id, RIGHT))
        self.canvas.addtag_withtag(element_terminal(new_id, RIGHT),
                                   self.term_right)

    def move_to(self, x, y):
        dx, dy = x - self.x, y - self.y
        self.x, self.y = x, y
        for item in (self.rect, self.label, self.name_text,
                     self.term_left, self.term_right):
            self.canvas.move(item, dx, dy)

    def delete(self):
        for item in (self.rect, self.label, self.name_text,
                     self.term_left, self.term_right):
            self.canvas.delete(item)


class CanvasWire:
    def __init__(self, canvas, start_term, end_term):
        self.canvas = canvas
        self.start_term = start_term
        self.end_term = end_term
        self.tag = f"wire_{id(self)}"
        self.line_id = None
        self.update_line()

    @staticmethod
    def _center(coords):
        return ((coords[0] + coords[2]) / 2, (coords[1] + coords[3]) / 2)

    def update_line(self):
        start = self.canvas.coords(self.start_term)
        end = self.canvas.coords(self.end_term)
        if not start or not end:
            return
        x0, y0 = self._center(start)
        x1, y1 = self._center(end)
        if self.line_id is not None:
            self.canvas.coords(self.line_id, x0, y0, x1, y1)
        else:
            self.line_id = self.canvas.create_line(
                x0, y0, x1, y1, fill="black", width=2, tags=(self.tag,))
            self.canvas.tag_lower(self.line_id)

    def delete(self):
        if self.line_id is not None:
            self.canvas.delete(self.line_id)
            self.line_id = None


# --------------------------------------------------------------------- editor
class GraphicalCircuitEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None):
        super().__init__(parent)
        self.on_update_callback = on_update_callback
        self.elements: Dict[str, CanvasElement] = {}
        self.ports: Dict[str, PortElement] = {}
        self.wires: List[CanvasWire] = []
        self.selected_obj = None
        self.drag_start = None
        self.drag_origin = None
        self.connecting = False
        self.connect_start = None  # terminal label

        self._create_widgets()
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)

    # ------------------------------------------------------------------ widgets
    def _create_widgets(self):
        lib_frame = ttk.LabelFrame(self, text="Library", width=120)
        lib_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        lib_frame.pack_propagate(False)

        for label, elem_type in ELEMENT_BUTTONS:
            tk.Button(lib_frame, text=label, width=3,
                      command=lambda t=elem_type: self.add_element(t)
                      ).pack(pady=2)
        ttk.Label(lib_frame, text="Port:").pack(pady=(10, 2))
        tk.Button(lib_frame, text="o", width=3,
                  command=self.add_port).pack(pady=2)

        right_frame = ttk.Frame(self)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

        canvas_frame = ttk.Frame(right_frame)
        canvas_frame.pack(expand=True, fill=tk.BOTH)
        self.canvas = tk.Canvas(canvas_frame, bg="white",
                                width=800, height=300)
        self.canvas.pack(expand=True, fill=tk.BOTH)

        toolbar = ttk.Frame(right_frame)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="Wire mode",
                   command=self.start_connect_mode).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Select mode",
                   command=self.stop_connect_mode).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Delete selected",
                   command=self.delete_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Clear all",
                   command=self.clear_all).pack(side=tk.LEFT, padx=2)
        self.mode_label = ttk.Label(toolbar, text="Mode: select")
        self.mode_label.pack(side=tk.LEFT, padx=10)

        table_frame = ttk.LabelFrame(self, text="Element parameters")
        table_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True,
                         padx=5, pady=5)
        self.param_table = ParamTable(table_frame)
        self.param_table.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------ editing
    def add_element(self, elem_type: ElementType):
        base = elem_type.value
        count = 1
        while f"{base}{count}" in self.elements:
            count += 1
        elem_id = f"{base}{count}"
        circuit_elem = CircuitElement(elem_type, elem_id)
        x = 120 + (len(self.elements) % 5) * 90
        y = 120 + (len(self.elements) // 5) * 70
        self.elements[elem_id] = CanvasElement(self.canvas, self,
                                               circuit_elem, x, y)
        self._refresh_params()
        self._notify()

    def add_port(self):
        if len(self.ports) >= 2:
            messagebox.showinfo("Ports", "A circuit needs exactly two ports; "
                                         "two already exist.", parent=self)
            return
        count = len(self.ports) + 1
        port_id = f"PORT{count}"
        x, y = 60, 120 + (count - 1) * 160
        self.ports[port_id] = PortElement(self.canvas, self, x, y, port_id)
        self._notify()

    def rename_element(self, old_id, new_id):
        if new_id in self.elements or new_id in self.ports:
            messagebox.showerror("Error", "Name already in use.", parent=self)
            return
        elem = self.elements.pop(old_id)
        elem.rename(new_id)
        self.elements[new_id] = elem
        self._rewire_after_rename(old_id, new_id)
        self._refresh_params()
        self._notify()

    def rename_port(self, old_id, new_id):
        if new_id in self.elements or new_id in self.ports:
            messagebox.showerror("Error", "Name already in use.", parent=self)
            return
        port = self.ports.pop(old_id)
        port.rename(new_id)
        self.ports[new_id] = port
        self._rewire_after_rename(old_id, new_id)
        self._notify()

    def _rewire_after_rename(self, old_id, new_id):
        for wire in self.wires:
            wire.start_term = self._rename_term(wire.start_term, old_id, new_id)
            wire.end_term = self._rename_term(wire.end_term, old_id, new_id)
            wire.update_line()

    @staticmethod
    def _rename_term(term, old_id, new_id):
        try:
            owner = terminal_owner(term)
        except ValueError:
            return term
        if owner != old_id:
            return term
        side = term.split("_")[-1]
        if side == "port":
            return port_terminal(new_id)
        return element_terminal(new_id, side)

    # --------------------------------------------------------------- mouse I/O
    def on_canvas_click(self, event):
        items = self.canvas.find_closest(event.x, event.y)
        if not items:
            self.deselect_all()
            return
        item = items[0]
        tags = self.canvas.gettags(item)

        if self.connecting:
            if any(tag.startswith("term_") for tag in tags):
                self._handle_terminal_click(item, tags)
            return

        for tag in tags:
            if tag in self.elements:
                self._select(self.elements[tag])
                return
            if tag in self.ports:
                self._select(self.ports[tag])
                return
        self.deselect_all()

    def _select(self, obj):
        self.deselect_all()
        self.selected_obj = obj
        self.drag_start = None
        if isinstance(obj, CanvasElement):
            self.canvas.itemconfig(obj.rect, outline="red")

    def deselect_all(self):
        if self.selected_obj is not None and isinstance(self.selected_obj,
                                                        CanvasElement):
            self.canvas.itemconfig(self.selected_obj.rect, outline="black")
        self.selected_obj = None
        self.drag_start = None
        self.drag_origin = None

    def on_canvas_drag(self, event):
        if self.connecting or self.selected_obj is None:
            return
        if self.drag_start is None:
            self.drag_start = (event.x, event.y)
            self.drag_origin = (self.selected_obj.x, self.selected_obj.y)
        new_x = self.drag_origin[0] + (event.x - self.drag_start[0])
        new_y = self.drag_origin[1] + (event.y - self.drag_start[1])
        self.selected_obj.move_to(new_x, new_y)
        for wire in self.wires:
            wire.update_line()

    def on_canvas_release(self, _event):
        self.drag_start = None
        self.drag_origin = None

    # --------------------------------------------------------------- wire mode
    def start_connect_mode(self):
        self.connecting = True
        self.mode_label.config(text="Mode: wire (click terminals)")
        self._reset_connect()

    def stop_connect_mode(self):
        self.connecting = False
        self.mode_label.config(text="Mode: select")
        self._reset_connect()

    def _reset_connect(self):
        if self.connect_start is not None:
            self.canvas.itemconfig(self.connect_start, fill="red")
            self.connect_start = None

    def _handle_terminal_click(self, item, tags):
        term_id = next((t for t in tags if t.startswith("term_")), None)
        if term_id is None:
            return
        if self.connect_start is None:
            self.connect_start = term_id
            self.canvas.itemconfig(item, fill="green")
            return
        start_term = self.connect_start
        if terminal_owner(start_term) == terminal_owner(term_id):
            messagebox.showwarning("Wiring error",
                                   "Cannot wire two terminals of the same "
                                   "object.", parent=self)
            self._reset_connect()
            return
        # Avoid duplicate wires
        pair = {start_term, term_id}
        for wire in self.wires:
            if {wire.start_term, wire.end_term} == pair:
                self._reset_connect()
                return
        self.wires.append(CanvasWire(self.canvas, start_term, term_id))
        self._reset_connect()
        self._notify()

    # ------------------------------------------------------------------ delete
    def delete_selected(self):
        obj = self.selected_obj
        if obj is None:
            messagebox.showinfo("Info", "Select an element or port first.",
                                parent=self)
            return
        obj_id = obj.id
        obj.delete()
        if isinstance(obj, CanvasElement):
            del self.elements[obj_id]
        else:
            del self.ports[obj_id]
        doomed = [w for w in self.wires
                  if terminal_owner(w.start_term) == obj_id
                  or terminal_owner(w.end_term) == obj_id]
        for wire in doomed:
            wire.delete()
            self.wires.remove(wire)
        self.selected_obj = None
        self._refresh_params()
        self._notify()

    def clear_all(self):
        for elem in self.elements.values():
            elem.delete()
        self.elements.clear()
        for port in self.ports.values():
            port.delete()
        self.ports.clear()
        for wire in self.wires:
            wire.delete()
        self.wires.clear()
        self.selected_obj = None
        self._reset_connect()
        self.connecting = False
        self.mode_label.config(text="Mode: select")
        self._refresh_params()
        self._notify()

    # ------------------------------------------------------------------ circuit
    def get_circuit(self) -> Tuple[CircuitNode, ParamState]:
        """Build the circuit tree from the current wiring.

        Raises ValueError if the wiring does not reduce to a series/parallel
        circuit with exactly two port nodes.
        """
        elements = {eid: e.circuit_elem for eid, e in self.elements.items()}
        wires = [(w.start_term, w.end_term) for w in self.wires]
        node = build_circuit_from_netlist(elements, wires, self.ports.keys())
        return node, self.param_table.get_state()

    def set_circuit(self, node: CircuitNode, param_state: ParamState = None):
        """Replace the canvas with the elements of a circuit tree.

        Wires cannot be reconstructed from the tree alone, so elements are
        placed on a grid and must be re-wired (or load a template that has a
        layout section, see :meth:`load_layout`).
        """
        self.clear_all()
        x, y = 120, 120
        for i, elem in enumerate(node.iter_elements()):
            placed = CircuitElement(elem.type, elem.name)
            self.elements[elem.name] = CanvasElement(
                self.canvas, self, placed, x, y)
            x += 90
            if (i + 1) % 5 == 0:
                x = 120
                y += 70
        for port_id in ("PORT1", "PORT2"):
            self.ports[port_id] = PortElement(self.canvas, self, 60,
                                              120 if port_id == "PORT1" else 280,
                                              port_id)
        self._refresh_params()
        if param_state:
            self.param_table.set_state(param_state)
        self._notify()

    def is_empty(self) -> bool:
        return not self.elements

    # ------------------------------------------------------------------ layout
    def layout_dict(self) -> dict:
        """Canvas geometry for embedding into a circuit template file."""
        return {
            "elements": {eid: {"x": e.x, "y": e.y}
                         for eid, e in self.elements.items()},
            "ports": {pid: {"x": p.x, "y": p.y}
                      for pid, p in self.ports.items()},
            "wires": [[w.start_term, w.end_term] for w in self.wires],
        }

    def load_layout(self, payload: dict):
        """Restore a canvas from a circuit template payload that contains a
        ``layout`` section (written together with the circuit topology)."""
        layout = payload.get("layout")
        if not layout:
            raise ValueError("This template file has no layout section.")
        self.clear_all()

        # Rebuild elements with the types recorded in the topology section.
        from core import parse_circuit_expression
        element_types = {str(k): ElementType(str(v))
                         for k, v in payload["elements"].items()}
        node = parse_circuit_expression(str(payload["circuit"]),
                                        element_types)
        type_by_name = {elem.name: elem.type for elem in node.iter_elements()}
        for elem_id, info in layout.get("elements", {}).items():
            elem_type = type_by_name.get(elem_id)
            if elem_type is None:
                continue
            circuit_elem = CircuitElement(elem_type, elem_id)
            self.elements[elem_id] = CanvasElement(
                self.canvas, self, circuit_elem, info["x"], info["y"])
        for port_id, info in layout.get("ports", {}).items():
            self.ports[port_id] = PortElement(self.canvas, self,
                                              info["x"], info["y"], port_id)
        for start, end in layout.get("wires", []):
            if self.canvas.coords(start) and self.canvas.coords(end):
                self.wires.append(CanvasWire(self.canvas, start, end))

        self._refresh_params()
        raw = payload.get("parameters", {})
        state = {}
        for name, entry in raw.items():
            if isinstance(entry, dict):
                state[str(name)] = (float(entry.get("value", 0.0)),
                                    float(entry.get("lower", 0.0)),
                                    float(entry.get("upper", 0.0)),
                                    bool(entry.get("fixed", False)))
        if state:
            try:
                self.param_table.set_state(state)
            except Exception:
                pass
        self._notify()

    # ------------------------------------------------------------------ params
    def _refresh_params(self):
        rows = []
        for elem_id, elem in self.elements.items():
            spec = elem.circuit_elem.spec
            for i, pname in enumerate(spec.params):
                rows.append((f"{elem_id}_{pname}", spec.defaults[i],
                             spec.bounds[i][0], spec.bounds[i][1], False,
                             spec.units[i]))
        self.param_table.set_rows(rows)

    def _notify(self):
        if self.on_update_callback:
            self.on_update_callback()
