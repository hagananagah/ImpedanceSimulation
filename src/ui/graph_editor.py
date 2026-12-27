"""Graphical custom circuit editor.

Elements and ports are placed on a canvas and wired by clicking two
terminals (the red dots) one after another.  The resulting netlist is
reduced to a series/parallel circuit tree by
``core.netlist.build_circuit_from_netlist``.  Element positions and wires
can be stored inside a circuit template file as an optional ``layout``
section.

Interaction summary:

* **wire**: click a terminal, then click the second terminal (Esc cancels);
* **move**: drag an element body or a port ring;
* **pan**: drag an empty canvas area;
* **zoom**: mouse wheel around the cursor position;
* **delete**: click an element/port/wire to select it, then "Delete selected".
"""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Tuple

from core import (CircuitElement, CircuitNode, Connection, ElementType,
                  build_circuit_from_netlist, element_terminal,
                  port_terminal, terminal_owner)
from core.netlist import LEFT, RIGHT, wires_for_circuit

from .dpi import sc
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

CLICK_HALO = 9      # px search radius when looking for a terminal
TERMINAL_R = 7      # element terminal radius
TERMINAL_SLACK = 2  # px tolerance around the terminal's actual shape
PORT_TERMINAL_R = 5

ZOOM_STEP = 1.1     # per mouse wheel notch
ZOOM_MIN = 0.2
ZOOM_MAX = 5.0

HINT_TEXT = ("Wire: click two red terminals (Esc cancels).  "
             "Move: drag element body / port ring.  "
             "Pan: drag empty area.  Zoom: mouse wheel.  "
             "Rename: double-click.  Delete: select, then button.")


# ---------------------------------------------------------------- canvas items
class PortElement:
    RADIUS = 12

    def __init__(self, canvas, editor, x, y, port_id=None):
        self.canvas = canvas
        self.editor = editor
        self.id = port_id or f"PORT_{id(self)}"
        self.x = x
        self.y = y
        self.draw()

    def draw(self):
        r = sc(self.RADIUS)
        self.circle = self.canvas.create_oval(
            self.x - r, self.y - r, self.x + r, self.y + r,
            fill="yellow", outline="black", width=2, tags=("port", self.id))
        tr = sc(PORT_TERMINAL_R)
        self.terminal = self.canvas.create_oval(
            self.x - tr, self.y - tr, self.x + tr, self.y + tr,
            fill="red", outline="black",
            tags=("terminal", port_terminal(self.id)))
        self.text = self.canvas.create_text(
            self.x, self.y - r - 6, text=self.id,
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
        w, h = sc(self.WIDTH) // 2, sc(self.HEIGHT) // 2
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
        r = sc(TERMINAL_R)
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

    def set_selected(self, selected: bool):
        if self.line_id is not None:
            self.canvas.itemconfig(
                self.line_id, fill="orange" if selected else "black",
                width=3 if selected else 2)

    def delete(self):
        if self.line_id is not None:
            self.canvas.delete(self.line_id)
            self.line_id = None


# --------------------------------------------------------------------- editor
class GraphicalCircuitEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None):
        super().__init__(parent)
        self.on_update_callback = on_update_callback
        self.version = 0  # bumped on every mutation, used for tab sync
        self.elements: Dict[str, CanvasElement] = {}
        self.ports: Dict[str, PortElement] = {}
        self.wires: List[CanvasWire] = []
        self.selected_obj = None
        self.selected_wire: Optional[CanvasWire] = None
        self.drag_start = None
        self.drag_origin = None
        self.connect_start = None  # terminal label of the pending wire start
        self._temp_line = None     # rubber-band preview while wiring
        self._panning = False      # dragging empty canvas area pans the view
        self._zoom_scale = 1.0     # accumulated wheel zoom factor

        self._create_widgets()
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Escape>", self.on_escape)
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)  # Windows/macOS
        self.canvas.bind("<Button-4>", self.on_mousewheel)    # Linux wheel up
        self.canvas.bind("<Button-5>", self.on_mousewheel)    # Linux wheel down

    # ------------------------------------------------------------------ widgets
    def _create_widgets(self):
        # Grid, because pack only clips the LAST-packed slave on a deficit:
        # with weights, the canvas row and the parameter table share the
        # shrink proportionally while the fixed toolbar row always keeps
        # its height (the table has its own scrollbar).
        self.rowconfigure(0, weight=1)   # canvas row: flexible
        self.rowconfigure(1, weight=0)   # toolbar row: fixed
        self.rowconfigure(2, weight=1)   # parameter table: flexible
        self.columnconfigure(0, weight=0)  # library: fixed
        self.columnconfigure(1, weight=1)  # canvas: flexible

        lib_frame = ttk.LabelFrame(self, text="Library", width=sc(124))
        lib_frame.grid(row=0, column=0, sticky="ns", padx=3, pady=3)
        lib_frame.pack_propagate(False)

        for label, elem_type in ELEMENT_BUTTONS:
            tk.Button(lib_frame, text=label, width=max(3, len(label)),
                      command=lambda t=elem_type: self.add_element(t)
                      ).pack(pady=2)
        ttk.Label(lib_frame, text="Port:").pack(pady=(10, 2))
        tk.Button(lib_frame, text="o", width=3,
                  command=self.add_port).pack(pady=2)

        canvas_frame = ttk.Frame(self)
        canvas_frame.grid(row=0, column=1, sticky="nsew")
        self.canvas = tk.Canvas(canvas_frame, bg="white",
                                width=sc(380), height=sc(220))
        self.canvas.pack(expand=True, fill=tk.BOTH)

        toolbar = ttk.Frame(self)
        toolbar.grid(row=1, column=0, columnspan=2, sticky="ew")
        ttk.Button(toolbar, text="Delete selected",
                   command=self.delete_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="Clear all",
                   command=self.clear_all).pack(side=tk.LEFT, padx=2)
        self.mode_label = ttk.Label(toolbar, text=HINT_TEXT,
                                    foreground="gray40")
        self.mode_label.pack(side=tk.LEFT, padx=10)

        table_frame = ttk.LabelFrame(self, text="Element parameters")
        table_frame.grid(row=2, column=0, columnspan=2, sticky="nsew",
                         padx=5, pady=5)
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
    def add_element(self, elem_type: ElementType):
        base = "Ls" if elem_type == ElementType.INDUCTOR else elem_type.value
        count = 1
        while f"{base}{count}" in self.elements:
            count += 1
        elem_id = f"{base}{count}"
        circuit_elem = CircuitElement(elem_type, elem_id)
        x = 120 + (len(self.elements) % 5) * 100
        y = 110 + (len(self.elements) // 5) * 80
        elem = CanvasElement(self.canvas, self, circuit_elem, x, y)
        self.elements[elem_id] = elem
        self._apply_zoom_to((elem.rect, elem.label, elem.name_text,
                             elem.term_left, elem.term_right), x, y)
        self._refresh_params()
        self._notify()

    def add_port(self):
        if len(self.ports) >= 2:
            messagebox.showinfo("Ports", "A circuit needs exactly two ports; "
                                         "two already exist.", parent=self)
            return
        count = len(self.ports) + 1
        port_id = f"PORT{count}"
        x, y = 60, 110 + (count - 1) * 170
        port = PortElement(self.canvas, self, x, y, port_id)
        self.ports[port_id] = port
        self._apply_zoom_to((port.circle, port.terminal, port.text), x, y)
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
    def _terminal_at(self, x, y):
        """Canvas item id of the terminal under the click, or None.

        ``x``/``y`` are CANVAS coordinates (already converted with
        ``canvasx``/``canvasy``); window coordinates differ from them once
        the view has been panned.  Candidates are found with a search halo,
        then verified against the terminal's actual bounding box (plus a
        small slack) so that the draggable ring of a port is not swallowed
        by the terminal hit zone.
        """
        halo = sc(CLICK_HALO)
        slack = sc(TERMINAL_SLACK)
        for item in self.canvas.find_overlapping(
                x - halo, y - halo, x + halo, y + halo):
            if "terminal" not in self.canvas.gettags(item):
                continue
            x0, y0, x1, y1 = self.canvas.coords(item)
            if (x0 - slack <= x <= x1 + slack
                    and y0 - slack <= y <= y1 + slack):
                return item
        return None

    def on_canvas_click(self, event):
        self.canvas.focus_set()
        # the canvas view may be panned: convert window to canvas coords
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        term_item = self._terminal_at(cx, cy)
        if term_item is not None:
            self._handle_terminal_click(term_item)
            return
        if self.connect_start is not None:
            self._reset_connect()
            return
        hits = self.canvas.find_overlapping(cx - 4, cy - 4, cx + 4, cy + 4)
        for item in reversed(hits):  # topmost first
            tags = self.canvas.gettags(item)
            for tag in tags:
                if tag in self.elements:
                    self._select(self.elements[tag])
                    return
                if tag in self.ports:
                    self._select(self.ports[tag])
                    return
            for wire in self.wires:
                if wire.line_id == item:
                    self._select_wire(wire)
                    return
        # empty area: start panning the canvas view
        self.deselect_all()
        self._panning = True
        self.canvas.scan_mark(event.x, event.y)

    def _select(self, obj):
        self.deselect_all()
        self.selected_obj = obj
        self.drag_start = None
        if isinstance(obj, CanvasElement):
            self.canvas.itemconfig(obj.rect, outline="red")
        else:
            self.canvas.itemconfig(obj.circle, outline="red")

    def _select_wire(self, wire):
        self.deselect_all()
        self.selected_wire = wire
        wire.set_selected(True)

    def deselect_all(self):
        if self.selected_obj is not None:
            item = (self.selected_obj.rect
                    if isinstance(self.selected_obj, CanvasElement)
                    else self.selected_obj.circle)
            self.canvas.itemconfig(item, outline="black")
        if self.selected_wire is not None:
            self.selected_wire.set_selected(False)
        self.selected_obj = None
        self.selected_wire = None
        self.drag_start = None
        self.drag_origin = None

    def on_canvas_drag(self, event):
        if self._panning:
            self.canvas.scan_dragto(event.x, event.y, gain=1)
            return
        if self.connect_start is not None or self.selected_obj is None:
            return
        # element positions live in canvas coords; convert the event first
        cx = self.canvas.canvasx(event.x)
        cy = self.canvas.canvasy(event.y)
        if self.drag_start is None:
            self.drag_start = (cx, cy)
            self.drag_origin = (self.selected_obj.x, self.selected_obj.y)
        new_x = self.drag_origin[0] + (cx - self.drag_start[0])
        new_y = self.drag_origin[1] + (cy - self.drag_start[1])
        self.selected_obj.move_to(new_x, new_y)
        for wire in self.wires:
            wire.update_line()

    def on_canvas_release(self, _event):
        self._panning = False
        self.drag_start = None
        self.drag_origin = None

    def on_motion(self, event):
        if self.connect_start is not None and self._temp_line is not None:
            coords = self.canvas.coords(self._temp_line)
            self.canvas.coords(self._temp_line, coords[0], coords[1],
                               self.canvas.canvasx(event.x),
                               self.canvas.canvasy(event.y))

    def on_escape(self, _event):
        self._reset_connect()

    # ------------------------------------------------------------------- zoom
    def on_mousewheel(self, event):
        # <MouseWheel> carries event.delta (+/-120 per notch on Windows,
        # small values on macOS); X11 sends Button-4/5 events instead
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            factor = ZOOM_STEP
        else:
            factor = 1.0 / ZOOM_STEP
        self._zoom_at(event.x, event.y, factor)

    def _zoom_at(self, x, y, factor):
        """Scale all canvas items by ``factor`` around the cursor position.

        The tracked element/port centers are transformed with the same map
        so that dragging, hit-testing and template saving stay consistent.
        """
        new_scale = self._zoom_scale * factor
        if not ZOOM_MIN <= new_scale <= ZOOM_MAX:
            return
        self._zoom_scale = new_scale
        cx, cy = self.canvas.canvasx(x), self.canvas.canvasy(y)
        self.canvas.scale("all", cx, cy, factor, factor)
        for obj in list(self.elements.values()) + list(self.ports.values()):
            obj.x = cx + (obj.x - cx) * factor
            obj.y = cy + (obj.y - cy) * factor
        self._update_scrollregion()

    def _apply_zoom_to(self, items, x, y):
        """Newly created items are drawn unscaled; match the current zoom."""
        if self._zoom_scale == 1.0:
            return
        for item in items:
            self.canvas.scale(item, x, y, self._zoom_scale, self._zoom_scale)

    # ------------------------------------------------------------------ wiring
    def _reset_connect(self):
        if self.connect_start is not None:
            self.canvas.itemconfig(self.connect_start, fill="red")
            self.connect_start = None
        if self._temp_line is not None:
            self.canvas.delete(self._temp_line)
            self._temp_line = None
        self.mode_label.config(text=HINT_TEXT, foreground="gray40")

    def _handle_terminal_click(self, item):
        term_id = next((t for t in self.canvas.gettags(item)
                        if t.startswith("term_")), None)
        if term_id is None:
            return
        if self.connect_start is None:
            self.deselect_all()
            self.connect_start = term_id
            self.canvas.itemconfig(item, fill="green")
            x0, y0 = CanvasWire._center(self.canvas.coords(item))
            self._temp_line = self.canvas.create_line(
                x0, y0, x0, y0, fill="green", dash=(4, 3))
            self.mode_label.config(
                text=f"Wiring from {term_id}: click the second terminal "
                     f"(Esc cancels)", foreground="green")
            return
        start_term = self.connect_start
        if terminal_owner(start_term) == terminal_owner(term_id):
            messagebox.showwarning("Wiring error",
                                   "Cannot wire two terminals of the same "
                                   "object.", parent=self)
            self._reset_connect()
            return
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
        if self.selected_wire is not None:
            wire = self.selected_wire
            wire.delete()
            self.wires.remove(wire)
            self.selected_wire = None
            self._notify()
            return
        obj = self.selected_obj
        if obj is None:
            messagebox.showinfo("Info", "Select an element, port or wire "
                                        "first.", parent=self)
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
        self.selected_wire = None
        self._reset_connect()
        self._zoom_scale = 1.0  # new content is drawn unscaled
        # empty scrollregion: the next content triggers a view reset
        self.canvas.configure(scrollregion="")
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

    # automatic layout grid
    _EL_PITCH_X = 92    # horizontal space reserved per element
    _EL_PITCH_Y = 74    # vertical space reserved per element row
    _GAP_X = 10
    _GAP_Y = 16

    def set_circuit(self, node: CircuitNode, param_state: ParamState = None):
        """Replace the canvas with an auto-laid-out, auto-wired rendering of
        the circuit tree ``node`` (used for template loading and for syncing
        from the text circuit editor)."""
        self.clear_all()
        if node.is_empty:
            self._notify()
            return
        x0, y0 = 110, 50
        total_w, _total_h = self._place(node, x0, y0)
        port_y = y0 + self._EL_PITCH_Y // 2
        self.ports["PORT1"] = PortElement(self.canvas, self, x0 - 50,
                                          port_y, "PORT1")
        self.ports["PORT2"] = PortElement(self.canvas, self,
                                          x0 + total_w + 50, port_y,
                                          "PORT2")
        for start, end in wires_for_circuit(node):
            self.wires.append(CanvasWire(self.canvas, start, end))
        self._refresh_params()
        if param_state:
            self.param_table.set_state(param_state)
        self._notify()

    def _place(self, child, x, y) -> Tuple[int, int]:
        """Create canvas items for ``child`` at grid position (x, y).

        Connections are folded left-to-right: series children go to the
        right of the accumulated block, parallel children below it.
        Returns the (width, height) of the occupied bounding box.
        """
        if isinstance(child, CircuitElement):
            placed = CircuitElement(child.type, child.name)
            self.elements[child.name] = CanvasElement(
                self.canvas, self, placed,
                x + self._EL_PITCH_X // 2, y + self._EL_PITCH_Y // 2)
            return self._EL_PITCH_X, self._EL_PITCH_Y
        acc_w = acc_h = 0
        for i, sub in enumerate(child.children):
            if i == 0:
                acc_w, acc_h = self._place(sub, x, y)
                continue
            if child.connections[i - 1] == Connection.SERIES:
                w, h = self._place(sub, x + acc_w + self._GAP_X, y)
                acc_w += self._GAP_X + w
                acc_h = max(acc_h, h)
            else:
                w, h = self._place(sub, x, y + acc_h + self._GAP_Y)
                acc_h += self._GAP_Y + h
                acc_w = max(acc_w, w)
        return acc_w, acc_h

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
        self.version += 1
        self._update_scrollregion()
        if self.on_update_callback:
            self.on_update_callback()

    def _update_scrollregion(self):
        # generous margin: scan_dragto clamps the view to the scrollregion,
        # so panning only works as far as this padding reaches
        bbox = self.canvas.bbox("all")
        if bbox is None:
            return
        first_content = not self.canvas.cget("scrollregion")
        pad = sc(300)
        self.canvas.configure(scrollregion=(
            bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad))
        if first_content:
            # freshly (re)created content: show it at the top-left instead
            # of the padding margin (the view starts at the region origin)
            self._reset_view(bbox)

    def _reset_view(self, bbox, margin=20):
        sr = [float(v) for v in str(self.canvas.cget("scrollregion")).split()]
        width, height = sr[2] - sr[0], sr[3] - sr[1]
        margin = sc(margin)
        if width > 0:
            frac = (bbox[0] - margin - sr[0]) / width
            self.canvas.xview_moveto(min(max(frac, 0.0), 1.0))
        if height > 0:
            frac = (bbox[1] - margin - sr[1]) / height
            self.canvas.yview_moveto(min(max(frac, 0.0), 1.0))
