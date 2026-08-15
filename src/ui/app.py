"""Tkinter main window for the impedance fitting tool.

The GUI is a thin layer over the UI-independent ``core`` package: all
impedance math, data parsing, fitting and circuit handling lives there.
Start with ``python gui.py``.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("TkAgg")
import numpy as np
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                               NavigationToolbar2Tk)
from matplotlib.figure import Figure

from core import (CUSTOM_MODEL_KEY, CUSTOM_MODEL_LABEL, DEFAULT_CIRCUIT_DIR,
                  PREDEFINED_MODELS, QUICK_FIT_PRESETS, CircuitNode,
                  FitConfig, FitResult, WeightSpec, fit_impedance,
                  format_result_text, load_circuit_file, load_impedance_data,
                  read_circuit_payload, save_circuit_file, save_fit_curve,
                  write_result_file)
from .plotting import make_nyquist_bode_figure, make_residual_figure

from .dpi import display_scale, enable_dpi_awareness, sc
from .graph_editor import GraphicalCircuitEditor
from .param_table import ParamTable
from .text_editor import CircuitTextEditor

MODEL_LABELS = ([(m.label, key) for key, m in PREDEFINED_MODELS.items()]
                + [(CUSTOM_MODEL_LABEL, CUSTOM_MODEL_KEY)])


class ImpedanceFitApp:
    def __init__(self, root):
        self.root = root
        # apply display scaling first: every fixed pixel size below uses sc()
        self.scale = display_scale(root)
        self.root.title("Impedance Fitting Tool")
        # never request more than the screen holds (high-DPI scaling on a
        # small display would otherwise make Windows clamp the window and
        # clip the bottom of the layout)
        scr_w, scr_h = (self.root.winfo_screenwidth(),
                        self.root.winfo_screenheight())
        win_w = min(sc(1600), scr_w - 20)
        win_h = min(sc(950), scr_h - 70)
        self.root.geometry(f"{win_w}x{win_h}")
        self.root.minsize(min(sc(1250), win_w), min(sc(750), win_h))

        # data pool: name -> (freq, Z)
        self.data_sets: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.current_data_name: Optional[str] = None
        self.fit_result: Optional[FitResult] = None
        # region pre-fit selection state (manual press/drag/release events)
        self._region_selecting = False
        self._region_start: Optional[float] = None
        self._region_rect = None
        self._region_cids: List[int] = []
        self._region_xlim = None
        self._region_highlight = None  # scatter artist on the Nyquist axes
        self._region_marked = False    # a completed pre-fit left markers
        self._region_lines = None

        self.maxfev_var = tk.StringVar(value="10000")
        self.method_var = tk.StringVar(value="trf")
        self.weight_kind_var = tk.StringVar(value="modulus")
        self.weight_base_var = tk.StringVar(value="data")

        # editor lifecycle guards: programmatic loads must not count as
        # user edits; user edits make the circuit dirty (prompt before it is
        # replaced) and turn the model selection into "Custom circuit"
        self._loading_circuit = False
        self._editors_dirty = False
        self._last_model_label = ""

        self._create_widgets()

    # ------------------------------------------------------------------ layout
    def _create_widgets(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # ---- left sidebar: all controls; right: plot is the main body
        sidebar = ttk.Frame(self.root, width=sc(470), padding=6)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        right = ttk.Frame(self.root, padding=(0, 6, 6, 6))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 1. data files
        file_frame = ttk.LabelFrame(sidebar, text="1. Data files", padding=4)
        file_frame.pack(fill=tk.X, pady=(0, 4))
        row = ttk.Frame(file_frame)
        row.pack(fill=tk.X)
        ttk.Button(row, text="Load",
                   command=self.load_files).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Remove",
                   command=self.remove_current_data).pack(side=tk.LEFT, padx=2)
        ttk.Button(row, text="Clear",
                   command=self.clear_all_data).pack(side=tk.LEFT, padx=2)
        self.data_selector = ttk.Combobox(file_frame, values=[],
                                          state="readonly", width=20)
        self.data_selector.pack(fill=tk.X, padx=2, pady=2)
        self.data_selector.bind("<<ComboboxSelected>>", self.on_data_selected)
        self.file_label = ttk.Label(file_frame, text="No data loaded")
        self.file_label.pack(anchor=tk.W, padx=2)

        # 2. model selection
        model_frame = ttk.LabelFrame(sidebar, text="2. Circuit model",
                                     padding=4)
        model_frame.pack(fill=tk.X, pady=(0, 4))
        self.model_combo = ttk.Combobox(
            model_frame, values=[label for label, _ in MODEL_LABELS],
            state="readonly", width=48)
        self.model_combo.pack(fill=tk.X, padx=2)
        self.model_combo.bind("<<ComboboxSelected>>", self.on_model_change)
        # intentionally left empty at startup: choosing a model loads its
        # circuit into the editors

        # 3. fit settings
        opt_frame = ttk.LabelFrame(sidebar, text="3. Fit settings", padding=4)
        opt_frame.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(opt_frame, text="Max iter:").grid(row=0, column=0,
                                                    sticky=tk.W)
        ttk.Entry(opt_frame, textvariable=self.maxfev_var,
                  width=8).grid(row=0, column=1, padx=2, sticky=tk.W)
        ttk.Label(opt_frame, text="Method:").grid(row=0, column=2,
                                                  sticky=tk.W)
        ttk.Combobox(opt_frame, textvariable=self.method_var,
                     values=["trf", "dogbox", "lm"], state="readonly",
                     width=7).grid(row=0, column=3, padx=2, sticky=tk.W)
        ttk.Label(opt_frame, text="(trf/dogbox bounded, lm unbounded)",
                  foreground="gray40").grid(row=0, column=4, sticky=tk.W)
        ttk.Label(opt_frame, text="Weight:").grid(row=1, column=0, pady=2,
                                                  sticky=tk.W)
        ttk.Combobox(opt_frame, textvariable=self.weight_kind_var,
                     values=["unit", "proportional", "modulus"],
                     state="readonly",
                     width=12).grid(row=1, column=1, columnspan=2, padx=2,
                                    pady=2, sticky=tk.W)
        ttk.Label(opt_frame, text="based on").grid(row=1, column=2,
                                                   sticky=tk.W)
        ttk.Combobox(opt_frame, textvariable=self.weight_base_var,
                     values=["data", "model"], state="readonly",
                     width=7).grid(row=1, column=3, padx=2, pady=2,
                                   sticky=tk.W)

        # action buttons: pack FIRST at the bottom of the sidebar.  Tk's
        # packer clips later-packed widgets when space runs out, so the
        # flexible notebook must come after everything that has to stay.
        btn_frame = ttk.Frame(sidebar)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        buttons = [
            ("Run fit", self.run_fit),
            ("Apply result", self.apply_result_to_initial),
            ("Export curve", self.export_results),
            ("Residuals", self.show_residual_window),
            ("Save circuit", self.save_template),
            ("Load circuit", self.load_template),
            ("Region pre-fit", self.start_region_select),
            ("Simulate", self.run_simulation),
        ]
        for i, (label, cmd) in enumerate(buttons):
            ttk.Button(btn_frame, text=label, command=cmd).grid(
                row=i // 4, column=i % 4, padx=2, pady=2, sticky=(tk.W, tk.E))
        for col in range(4):
            btn_frame.columnconfigure(col, weight=1)

        # editor notebook (fills the rest of the sidebar)
        left_notebook = ttk.Notebook(sidebar)
        left_notebook.pack(fill=tk.BOTH, expand=True, pady=(0, 4))
        left_notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)
        self.left_notebook = left_notebook

        self.preset_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.preset_frame, text="Model parameters")
        self.preset_table = ParamTable(self.preset_frame)
        self.preset_table.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.text_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.text_frame, text="Text circuit editor")
        self._loading_circuit = True  # editor constructors bump versions
        self.text_editor = CircuitTextEditor(
            self.text_frame, on_update_callback=self._on_editor_changed)
        self.text_editor.pack(fill=tk.BOTH, expand=True)

        self.graph_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.graph_frame, text="Graphical circuit editor")
        self.graph_editor = GraphicalCircuitEditor(
            self.graph_frame, on_update_callback=self._on_editor_changed)
        self.graph_editor.pack(fill=tk.BOTH, expand=True)
        self._loading_circuit = False

        self._prev_tab = str(self.preset_frame)
        self._synced = {"text": self.text_editor.version,
                        "graph": self.graph_editor.version}

        # ---- right side: plot (main body) + compact results strip
        # The results strip packs FIRST at the bottom: Tk's packer clips
        # later-packed widgets when space runs out, so the plot must come
        # last and be the area that shrinks.
        result_frame = ttk.LabelFrame(right, text="5. Fit results", padding=4)
        result_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
        text_frame = ttk.Frame(result_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        self.result_text = tk.Text(text_frame, height=6, wrap=tk.WORD,
                                   font=("TkFixedFont", 9))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL,
                                  command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        plot_frame = ttk.LabelFrame(right, text="4. Plots", padding=4)
        plot_frame.pack(fill=tk.BOTH, expand=True)
        plot_inner = ttk.Frame(plot_frame)
        plot_inner.pack(fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 5), dpi=sc(100))
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_inner)
        # a small requested size lets the canvas shrink in tight windows;
        # the figure follows the actual widget size via <Configure>
        plot_widget = self.canvas.get_tk_widget()
        plot_widget.configure(width=sc(480), height=sc(300))
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_inner,
                                            pack_toolbar=False)
        self.toolbar.update()
        self.status_label = ttk.Label(plot_inner, text="Ready",
                                      foreground="blue")
        # status at the very bottom, toolbar above it, canvas fills the rest
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, padx=5)
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        plot_widget.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------- data pool
    def load_files(self):
        files = filedialog.askopenfilenames(
            title="Select impedance data files",
            filetypes=[("Text files", "*.txt"), ("CSV files", "*.csv"),
                       ("All files", "*.*")])
        if not files:
            return
        for filepath in files:
            try:
                freq, Z = load_impedance_data(filepath)
            except Exception as exc:
                messagebox.showerror("Error",
                                     f"Failed to read {filepath}:\n{exc}")
                continue
            name = Path(filepath).name
            base, count = name, 1
            while name in self.data_sets:
                name = f"{base}_{count}"
                count += 1
            self.data_sets[name] = (freq, Z)
        self.data_selector["values"] = list(self.data_sets.keys())
        if self.data_sets:
            first = list(self.data_sets.keys())[0]
            self.data_selector.set(first)
            self._set_current_data(first)
        else:
            self._clear_display()

    def _set_current_data(self, name):
        if name not in self.data_sets:
            return
        self.current_data_name = name
        self.file_label.config(
            text=f"Current data: {name} ({len(self.data_sets[name][0])} points)")
        self.fit_result = None
        self.result_text.delete(1.0, tk.END)
        self.refresh_plot()

    def on_data_selected(self, _event):
        name = self.data_selector.get()
        if name:
            self._set_current_data(name)

    def remove_current_data(self):
        if not self.current_data_name:
            messagebox.showwarning("Warning", "No data set selected.")
            return
        del self.data_sets[self.current_data_name]
        self.data_selector["values"] = list(self.data_sets.keys())
        if self.data_sets:
            first = list(self.data_sets.keys())[0]
            self.data_selector.set(first)
            self._set_current_data(first)
        else:
            self._clear_display()
            self.data_selector.set("")
            self.file_label.config(text="No data loaded")

    def clear_all_data(self):
        if not self.data_sets:
            return
        if messagebox.askyesno("Confirm", "Remove all loaded data sets?"):
            self.data_sets.clear()
            self.data_selector["values"] = []
            self.data_selector.set("")
            self._clear_display()
            self.file_label.config(text="No data loaded")

    def _clear_display(self):
        self.current_data_name = None
        self.fit_result = None
        self._region_highlight = None
        self._region_marked = False
        self.fig.clear()
        self.canvas.draw()

    @property
    def current_data(self):
        if self.current_data_name is None:
            return None, None
        return self.data_sets[self.current_data_name]

    # ---------------------------------------------------------- model selection
    def _selected_model_key(self) -> Optional[str]:
        label = self.model_combo.get()
        for lab, key in MODEL_LABELS:
            if lab == label:
                return key
        return None

    def _set_preset_model(self, key):
        model = PREDEFINED_MODELS[key]
        rows = [(name, default, bounds[0], bounds[1], False, unit)
                for name, default, bounds, unit in zip(
                    model.param_names, model.defaults, model.bounds,
                    model.units)]
        self.preset_table.set_rows(rows, preserve=False)

    def on_model_change(self, _event=None):
        key = self._selected_model_key()
        if key is None:
            return
        if key == CUSTOM_MODEL_KEY:
            self._last_model_label = CUSTOM_MODEL_LABEL
            if self.left_notebook.select() == str(self.preset_frame):
                self.left_notebook.select(self.text_frame)
            return
        model = PREDEFINED_MODELS[key]
        # selecting a circuit replaces the editors' content; offer to save
        # a modified one first
        if not self._confirm_discard_editors():
            self.model_combo.set(self._last_model_label)  # revert selection
            return
        self._set_preset_model(key)
        path = DEFAULT_CIRCUIT_DIR / f"{key}.ckt"
        try:
            payload = read_circuit_payload(path)
            node, state = load_circuit_file(path)
        except Exception as exc:
            messagebox.showerror("Error",
                                 f"Failed to load model circuit {path}:\n{exc}")
            return
        self._last_model_label = model.label
        self._load_circuit_into_editors(payload, node, state)

    def _on_editor_changed(self):
        """Callback from both circuit editors on any mutation."""
        if self._loading_circuit:
            return
        self._editors_dirty = True
        # a hand-edited circuit is a custom circuit; make fitting use it
        key = self._selected_model_key()
        if key is not None and key != CUSTOM_MODEL_KEY:
            self.model_combo.set(CUSTOM_MODEL_LABEL)
            self._last_model_label = CUSTOM_MODEL_LABEL

    def on_tab_changed(self, _event):
        """Two-way sync between the text and graphical circuit editors.

        Switching a tab copies the circuit from the editor that changed
        since the last sync into the one being shown, so both editors always
        display the same circuit.
        """
        current = self.left_notebook.select()
        prev = self._prev_tab
        self._prev_tab = current
        if current == str(self.graph_frame) and prev == str(self.text_frame):
            if self.text_editor.version != self._synced["text"]:
                self._mirror_editors(self.text_editor)
        elif current == str(self.text_frame) and prev == str(self.graph_frame):
            if self.graph_editor.version != self._synced["graph"]:
                self._mirror_editors(self.graph_editor)

    def _mirror_editors(self, source):
        """Copy the circuit of one custom-circuit editor into the other."""
        self._loading_circuit = True  # programmatic sync is not a user edit
        try:
            if source is self.graph_editor:
                try:
                    node, state = self.graph_editor.get_circuit()
                except ValueError as exc:
                    self.status_label.config(
                        text=f"Graphical editor not synced: {exc}")
                    return
                # deep copy so the two editors never share element objects;
                # simplified() drops the wrapper nodes from netlist reduction
                self.text_editor.set_circuit(
                    CircuitNode.from_dict(node.simplified().to_dict()), state)
            else:
                node, state = self.text_editor.get_circuit()
                if node.is_empty:
                    return
                self.graph_editor.set_circuit(node, state)
            self._synced["text"] = self.text_editor.version
            self._synced["graph"] = self.graph_editor.version
        finally:
            self._loading_circuit = False

    def _load_circuit_into_editors(self, payload, node, state):
        """Show a circuit in both editors and raise the graphical tab."""
        self._loading_circuit = True
        try:
            if "layout" in payload:
                self.graph_editor.load_layout(payload)
            else:
                # no canvas layout: auto-place and auto-wire the tree
                self.graph_editor.set_circuit(node, state)
            self._mirror_editors(self.graph_editor)
        finally:
            self._loading_circuit = False
        self._editors_dirty = False
        self._prev_tab = str(self.graph_frame)
        self.left_notebook.select(self.graph_frame)

    def _confirm_discard_editors(self) -> bool:
        """When the user modified the circuit in an editor, offer to save it
        before it is replaced.  Returns False when the action is cancelled."""
        if not self._editors_dirty:
            return True
        current = self._editor_with_content()
        if current is None:
            return True
        choice = messagebox.askyesnocancel(
            "Unsaved circuit",
            "The circuit editor contains a modified circuit.\n\n"
            "Save it before replacing it?\n"
            "(Yes: save first - No: discard - Cancel: keep editing)")
        if choice is None:
            return False
        if choice:
            return self._save_circuit_to_file(current)
        return True

    def _current_editor(self):
        """The editor holding the custom circuit.

        On the preset-parameters tab no editor is visible; fall back to
        whichever editor currently holds a circuit.
        """
        tab = self.left_notebook.select()
        if tab == str(self.graph_frame):
            return self.graph_editor
        if tab == str(self.text_frame):
            return self.text_editor
        return self._editor_with_content()

    def _current_model_spec(self):
        """(model_func, param_names, units, param_state) for the selection.

        Raises ValueError with a user-readable message on problems.
        """
        key = self._selected_model_key()
        if key is None:
            raise ValueError("Select a circuit model first (section 2).")
        if key == CUSTOM_MODEL_KEY:
            editor = self._current_editor()
            if editor is None:
                raise ValueError("No circuit in the circuit editors yet; "
                                 "build one in the text or graphical editor "
                                 "tab first.")
            node, state = editor.get_circuit()
            if node.is_empty:
                raise ValueError("The circuit is empty; build a circuit "
                                 "first.")
            table = node.parameter_table()
            names = [row[0] for row in table]
            units = [row[3] for row in table]

            def model_func(f, *params, _node=node, _names=names):
                return _node.impedance(f, dict(zip(_names, params)))

            return model_func, names, units, state
        model = PREDEFINED_MODELS[key]
        return (model.func, list(model.param_names), list(model.units),
                self.preset_table.get_state())

    def _current_param_table(self) -> Optional[ParamTable]:
        if self._selected_model_key() == CUSTOM_MODEL_KEY:
            editor = self._current_editor()
            return editor.param_table if editor is not None else None
        return self.preset_table

    # -------------------------------------------------------------------- fit
    def run_fit(self):
        freq, Z_exp = self.current_data
        if freq is None:
            messagebox.showwarning("Warning", "Load an impedance data file "
                                              "first.")
            return
        try:
            maxfev = int(self.maxfev_var.get())
        except ValueError:
            messagebox.showerror("Error", "Max iterations must be an integer.")
            return
        try:
            model_func, names, units, state = self._current_model_spec()
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        p0 = [state[n][0] for n in names]
        lower = [state[n][1] for n in names]
        upper = [state[n][2] for n in names]
        fixed = [state[n][3] for n in names]
        config = FitConfig(method=self.method_var.get(), max_nfev=maxfev,
                           weight=WeightSpec(self.weight_kind_var.get(),
                                             self.weight_base_var.get()))
        self.status_label.config(text="Fitting...")
        self.root.update_idletasks()
        try:
            result = fit_impedance(freq, Z_exp, model_func, names,
                                   p0, lower, upper, fixed=fixed,
                                   config=config)
        except Exception as exc:
            self.status_label.config(text="Fit failed")
            messagebox.showerror("Fit failed", str(exc))
            return

        self.fit_result = result
        if not result.success:
            messagebox.showwarning("Fit warning",
                                   f"Optimizer did not fully converge: "
                                   f"{result.message}")
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(
            tk.END,
            format_result_text(result.param_names, result.values,
                               result.stderr, units, result.metrics))
        self.status_label.config(
            text=f"Fit done (nfev={result.nfev}, weighting "
                 f"{config.weight.label})")
        self.refresh_plot(fit=(freq, result.Z_fit, "Fitted"))

    def apply_result_to_initial(self):
        if self.fit_result is None:
            messagebox.showinfo("Info", "No fit result yet; run a fit first.")
            return
        table = self._current_param_table()
        if table is None:
            messagebox.showerror("Error", "No parameter table available.")
            return
        values = dict(zip(self.fit_result.param_names,
                          self.fit_result.values))
        table.set_values(values)
        messagebox.showinfo("Done", "Fit results copied to the initial "
                                    "values.")

    def export_results(self):
        if self.fit_result is None:
            messagebox.showwarning("Warning", "No fit result to export; run a "
                                              "fit first.")
            return
        filepath = filedialog.asksaveasfilename(
            title="Export fit result",
            defaultextension=".yaml",
            filetypes=[("Fit result file (YAML)", "*.yaml"),
                       ("Fitted curve (text)", "*.txt"),
                       ("All files", "*.*")])
        if not filepath:
            return
        freq, _ = self.current_data
        try:
            if filepath.lower().endswith((".yaml", ".yml")):
                key = self._selected_model_key()
                write_result_file(
                    filepath, self.fit_result,
                    self._current_units(), data_file=self.current_data_name,
                    model=None if key == CUSTOM_MODEL_KEY else key,
                    circuit_file=None,
                    weighting=f"{self.weight_base_var.get()}-"
                              f"{self.weight_kind_var.get()}",
                    method=self.method_var.get())
            else:
                save_fit_curve(filepath, freq, self.fit_result.Z_fit)
            messagebox.showinfo("Success", f"Result exported to:\n{filepath}")
        except Exception as exc:
            messagebox.showerror("Error", f"Export failed:\n{exc}")

    def _current_units(self):
        key = self._selected_model_key()
        if key in (None, CUSTOM_MODEL_KEY):
            try:
                node, _ = self._current_editor().get_circuit()
                return [row[3] for row in node.parameter_table()]
            except Exception:
                return None
        return list(PREDEFINED_MODELS[key].units)

    def show_residual_window(self):
        if self.fit_result is None:
            messagebox.showinfo("Info", "No fit result yet; run a fit first.")
            return
        freq, Z_exp = self.current_data
        fig = make_residual_figure(freq, Z_exp, self.fit_result.Z_fit,
                                   dpi=sc(100))
        win = tk.Toplevel(self.root)
        win.title("Residuals")
        win.geometry(f"{sc(800)}x{sc(500)}")
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(canvas, win)
        canvas.draw()

    # --------------------------------------------------------------- templates
    _EDITOR_TAB_HINT = ("Switch to the text or graphical circuit editor tab "
                        "first; circuit files describe custom circuits.")
    _VALID_CIRCUIT_HINT = ("\n\nA valid circuit needs exactly two ports and "
                           "every element wired into a series/parallel path "
                           "between them (graphical editor), or at least one "
                           "element (text editor).")

    def _editor_with_content(self):
        """The custom-circuit editor that currently holds a circuit, if any."""
        if not self.graph_editor.is_empty():
            return self.graph_editor
        if not self.text_editor.is_empty():
            return self.text_editor
        return None

    def _save_circuit_to_file(self, editor) -> bool:
        """Save the editor's circuit to a .ckt file; True when saved."""
        try:
            node, state = editor.get_circuit()
        except ValueError as exc:
            messagebox.showerror("Cannot save circuit",
                                 str(exc) + self._VALID_CIRCUIT_HINT)
            return False
        if node.is_empty:
            return True  # nothing to save
        filepath = filedialog.asksaveasfilename(
            title="Save circuit file",
            initialdir=DEFAULT_CIRCUIT_DIR,
            defaultextension=".ckt",
            filetypes=[("Circuit files", "*.ckt"),
                       ("All files", "*.*")])
        if not filepath:
            return False
        try:
            layout = (editor.layout_dict()
                      if isinstance(editor, GraphicalCircuitEditor) else None)
            save_circuit_file(filepath, node, state, layout=layout)
            messagebox.showinfo("Success", f"Circuit saved to:\n{filepath}")
            self._editors_dirty = False
            return True
        except Exception as exc:
            messagebox.showerror("Error", f"Save failed:\n{exc}")
            return False

    def save_template(self):
        editor = self._current_editor()
        if editor is None:
            messagebox.showinfo("Info", self._EDITOR_TAB_HINT)
            return
        if editor.is_empty():
            # the other editor may hold the circuit the user means
            other = (self.text_editor
                     if isinstance(editor, GraphicalCircuitEditor)
                     else self.graph_editor)
            if not other.is_empty():
                editor = other
        self._save_circuit_to_file(editor)

    def load_template(self):
        """Load a circuit file and show it in the editors.

        If an editor already holds a circuit, offer to save it first.  The
        loaded circuit goes into the graphical editor (restoring the saved
        canvas layout when present, otherwise auto-placed and auto-wired),
        is mirrored into the text editor, and the graphical tab is raised so
        the circuit is immediately visible.
        """
        if not self._confirm_discard_editors():
            return
        filepath = filedialog.askopenfilename(
            title="Load circuit file",
            initialdir=DEFAULT_CIRCUIT_DIR,
            filetypes=[("Circuit files", "*.ckt"),
                       ("All files", "*.*")])
        if not filepath:
            return
        try:
            payload = read_circuit_payload(filepath)
            node, state = load_circuit_file(filepath)
            self._load_circuit_into_editors(payload, node, state)
            # a loaded circuit file is a custom circuit; reflect that in the
            # model selection so fitting uses it
            self.model_combo.set(CUSTOM_MODEL_LABEL)
            self._last_model_label = CUSTOM_MODEL_LABEL
            messagebox.showinfo("Success", "Circuit loaded.")
        except Exception as exc:
            messagebox.showerror("Error", f"Load failed:\n{exc}")

    # ------------------------------------------------------------------ plots
    def refresh_plot(self, fit=None):
        # any rebuild of the figure drops region markers/scatter artists
        self._region_highlight = None
        self._region_marked = False
        if not self.data_sets:
            self.fig.clear()
            self.canvas.draw()
            return
        data_list = [(name, freq, Z)
                     for name, (freq, Z) in self.data_sets.items()]
        if fit is not None:
            freq, Z = self.data_sets[self.current_data_name]
            data_list = [(self.current_data_name, freq, Z)]
        make_nyquist_bode_figure(data_list,
                                 current=self.current_data_name,
                                 fit=fit, fig=self.fig)
        self.canvas.draw()

    # ---------------------------------------------------------- region pre-fit
    def start_region_select(self):
        freq, _ = self.current_data
        if freq is None:
            messagebox.showwarning("Warning", "Load data first.")
            return
        if self._selected_model_key() is None:
            messagebox.showwarning(
                "Warning", "Select a circuit model first (section 2); the "
                           "pre-fit result is mapped onto its parameters.")
            return
        if self._region_marked:
            # drop the previous pre-fit's red markers (and legend entry)
            # before selecting anew
            self.refresh_plot()
        if len(self.fig.axes) < 2:
            self.refresh_plot()
        self._clear_region_highlight()  # drop leftovers of a previous run
        if self._region_selecting:
            self._end_region_select()
        # Hide the navigation toolbar so its pan/zoom modes do not swallow
        # the mouse events used for the selection.
        self.toolbar.pack_forget()
        self._region_selecting = True
        self._region_start = None
        self._region_rect = None
        self._region_xlim = self.fig.axes[1].get_xlim()
        self._region_cids = [
            self.canvas.mpl_connect("button_press_event",
                                    self.on_region_press),
            self.canvas.mpl_connect("button_release_event",
                                    self.on_region_release),
            self.canvas.mpl_connect("motion_notify_event",
                                    self.on_region_motion),
        ]
        self.status_label.config(
            text="Region select: drag on the Bode plot to choose a "
                 "frequency range")

    def _region_axes(self):
        """Bode axes that accept selection events (magnitude + phase twin).

        The phase twin axis sits on top of the magnitude axis, so mouse
        events report it as ``inaxes``; both must be accepted.
        """
        return self.fig.axes[1:3] if len(self.fig.axes) >= 3 else []

    def on_region_press(self, event):
        if (not self._region_selecting
                or event.inaxes not in self._region_axes()
                or event.xdata is None):
            return
        self._region_start = event.xdata

    def on_region_motion(self, event):
        if (not self._region_selecting or self._region_start is None
                or event.xdata is None):
            return
        if self._region_rect is not None:
            self._region_rect.remove()
        x0, x1 = sorted((self._region_start, event.xdata))
        self._region_rect = self.fig.axes[1].axvspan(x0, x1, alpha=0.3,
                                                     color="yellow")
        # keep the axis range fixed while dragging (axvspan autoscales)
        self.fig.axes[1].set_xlim(self._region_xlim)
        self._update_region_highlight(x0, x1)
        self.canvas.draw_idle()

    def on_region_release(self, event):
        if (not self._region_selecting or self._region_start is None
                or event.xdata is None):
            return
        x0, x1 = sorted((self._region_start, event.xdata))
        self._update_region_highlight(x0, x1)
        self._end_region_select()
        self._on_region_selected(x0, x1)

    def _update_region_highlight(self, fmin, fmax):
        """Highlight the current data set's points inside [fmin, fmax] on
        the Nyquist axes; follows the region drag live (legacy behavior)."""
        freq, Z_exp = self.current_data
        if freq is None or not self.fig.axes:
            return
        indices = np.where((freq >= fmin) & (freq <= fmax))[0]
        self._clear_region_highlight()
        if len(indices) > 0:
            self._region_highlight = self.fig.axes[0].scatter(
                Z_exp.real[indices], -Z_exp.imag[indices],
                color="red", s=30, zorder=5, label="Selected region")

    def _clear_region_highlight(self):
        if self._region_highlight is None:
            return
        try:
            self._region_highlight.remove()
        except ValueError:
            pass  # already gone: the figure was rebuilt in the meantime
        self._region_highlight = None

    def _end_region_select(self):
        for cid in self._region_cids:
            self.canvas.mpl_disconnect(cid)
        self._region_cids = []
        self._region_selecting = False
        self._region_start = None
        if self._region_rect is not None:
            self._region_rect.remove()
            self._region_rect = None
        # re-insert before the canvas so the packer keeps its priority
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X,
                          before=self.canvas.get_tk_widget())
        self.status_label.config(text="Ready")

    def _on_region_selected(self, xmin, xmax):
        fmin, fmax = min(xmin, xmax), max(xmin, xmax)
        freq, Z_exp = self.current_data
        indices = np.where((freq >= fmin) & (freq <= fmax))[0]
        if len(indices) < 3:
            messagebox.showerror("Error", "Too few data points in the "
                                          "selected region.")
            return
        self._show_preset_circuit_dialog(indices)

    def _show_preset_circuit_dialog(self, indices):
        dialog = tk.Toplevel(self.root)
        dialog.title("Select preset circuit")
        dialog.geometry(f"{sc(300)}x{sc(400)}")
        dialog.transient(self.root)
        dialog.grab_set()
        ttk.Label(dialog, text="Circuit type:").pack(pady=10)
        circuit_var = tk.StringVar(value=next(iter(QUICK_FIT_PRESETS)))
        for label in QUICK_FIT_PRESETS:
            ttk.Radiobutton(dialog, text=label, variable=circuit_var,
                            value=label).pack(anchor=tk.W, padx=20)

        def do_fit():
            dialog.destroy()
            self.quick_fit_preset(circuit_var.get(), indices)

        ttk.Button(dialog, text="Fit", command=do_fit).pack(pady=20)

    def quick_fit_preset(self, circuit_type, indices):
        preset = QUICK_FIT_PRESETS[circuit_type]
        freq, Z_exp = self.current_data
        freq_r, Z_r = freq[indices], Z_exp[indices]
        config = FitConfig(method="trf", max_nfev=500,
                           weight=WeightSpec("unit", "data"))
        try:
            result = fit_impedance(freq_r, Z_r, preset.func,
                                   preset.param_names, preset.p0,
                                   preset.lower, preset.upper, config=config)
        except Exception as exc:
            messagebox.showerror("Pre-fit failed", str(exc))
            return
        if not result.success:
            messagebox.showwarning("Pre-fit warning",
                                   "Pre-fit did not fully converge, but the "
                                   "result may still be usable.")
        self._show_parameter_mapping_dialog(list(result.param_names),
                                            result.values)
        # highlight the fitted region on the Nyquist plot (tracked via
        # _region_marked so the next region pre-fit can clear it)
        self.refresh_plot()
        ax = self.fig.axes[0]
        Z_sel = Z_exp[indices]
        ax.plot(Z_sel.real, -Z_sel.imag, "o", color="red", markersize=5,
                label="Selected region")
        ax.legend()
        self._region_marked = True
        self.canvas.draw_idle()

    def _show_parameter_mapping_dialog(self, preset_names, preset_values):
        table = self._current_param_table()
        if table is None:
            messagebox.showerror("Error", "No parameter table available.")
            return
        current_names = table.names()
        if not current_names:
            messagebox.showerror("Error", "The current model has no "
                                          "parameters.")
            return
        try:
            current_state = table.get_state()
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("Parameter mapping")
        dialog.geometry(f"{sc(560)}x{sc(320)}")
        dialog.transient(self.root)
        dialog.grab_set()

        frame = ttk.Frame(dialog)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        for col, header in enumerate(["Preset param", "Preset value",
                                      "Map to current param",
                                      "Current initial value"]):
            ttk.Label(frame, text=header,
                      font=("Arial", 10, "bold")).grid(row=0, column=col,
                                                       padx=5, pady=5)

        combo_vars = []
        for i, (pname, pval) in enumerate(zip(preset_names, preset_values)):
            row = i + 1
            ttk.Label(frame, text=pname).grid(row=row, column=0, padx=5,
                                              pady=2)
            ttk.Label(frame, text=f"{pval:.4e}").grid(row=row, column=1,
                                                      padx=5, pady=2)
            var = tk.StringVar()
            combo = ttk.Combobox(frame, textvariable=var,
                                 values=[""] + current_names,
                                 state="readonly")
            combo.grid(row=row, column=2, padx=5, pady=2)
            default_match = next(
                (cn for cn in current_names
                 if pname.lower() in cn.lower() or cn.lower() in pname.lower()),
                "")
            var.set(default_match)
            combo_vars.append((var, pval))
            display = (f"{current_state[default_match][0]:.4e}"
                       if default_match else "")
            ttk.Label(frame, text=display).grid(row=row, column=3, padx=5,
                                                pady=2)

        def apply():
            values = {}
            for var, pval in combo_vars:
                target = var.get()
                if target:
                    values[target] = pval
            if values:
                table.set_values(values)
            dialog.destroy()
            messagebox.showinfo("Done", "Parameters updated.")

        ttk.Button(frame, text="Apply", command=apply).grid(
            row=len(combo_vars) + 1, column=0, columnspan=4, pady=10)

    # --------------------------------------------------------------- simulate
    def run_simulation(self):
        try:
            model_func, names, _units, state = self._current_model_spec()
        except ValueError as exc:
            messagebox.showerror("Error", str(exc))
            return
        p0 = [state[n][0] for n in names]
        freq, _ = self.current_data
        if freq is None:
            freq = np.logspace(-2, 6, 200)
        try:
            Z_sim = np.asarray(model_func(freq, *p0), dtype=complex)
        except Exception as exc:
            messagebox.showerror("Simulation failed", str(exc))
            return
        self.refresh_plot(fit=(freq, Z_sim, "Simulated"))
        self.status_label.config(text="Simulation done")


def main():
    enable_dpi_awareness()  # must run before the first window is created
    root = tk.Tk()
    ImpedanceFitApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
