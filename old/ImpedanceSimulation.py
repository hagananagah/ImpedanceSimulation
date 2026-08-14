# -*- coding: utf-8 -*-
"""
Created on Sun Mar  8 15:46:27 2026

@author: 86707
"""

import matplotlib
matplotlib.use('TkAgg')
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.optimize import least_squares
import io
from enum import Enum
from typing import List, Dict, Tuple, Optional, Set
import json

# ===================== 电路模型定义 =====================
class ElementType(Enum):
    RESISTOR = "R"
    CAPACITOR = "C"
    INDUCTOR = "L"
    CPE = "Q"
    WARBURG = "W"
    WARBURG_FINITE = "WF"

class CircuitElement:
    def __init__(self, elem_type: ElementType, name: str = None):
        self.type = elem_type
        self.name = name if name else elem_type.value
        if elem_type == ElementType.RESISTOR:
            self.params = ['R']
            self.defaults = [10.0]
            self.bounds = [(0, 1e15)]
            self.units = ['Ω']
        elif elem_type == ElementType.CAPACITOR:
            self.params = ['C']
            self.defaults = [1e-6]
            self.bounds = [(1e-20, 0.1)]
            self.units = ['F']
        elif elem_type == ElementType.INDUCTOR:
            self.params = ['L']
            self.defaults = [1e-6]
            self.bounds = [(0, 1)]
            self.units = ['H']
        elif elem_type == ElementType.CPE:
            self.params = ['Q', 'n']
            self.defaults = [1e-6, 0.8]
            self.bounds = [(1e-20, 0.1), (0.5, 1.0)]
            self.units = ['F·sⁿ⁻¹', '']
        elif elem_type == ElementType.WARBURG:
            self.params = ['sigma']
            self.defaults = [1e-6]
            self.bounds = [(0, 1e-3)]
            self.units = ['Ω·s⁻¹ᐟ²']
        elif elem_type == ElementType.WARBURG_FINITE:
            self.params = ['Y0', 'B']
            self.defaults = [1e-6, 1e-6]
            self.bounds = [(0, 1e-3), (0, 1e-3)]
            self.units = ['S·s⁻¹ᐟ²', 's¹ᐟ²']

    def __str__(self):
        return f"{self.type.value}({','.join(self.params)})"

class Connection(Enum):
    SERIES = "series"
    PARALLEL = "parallel"

class CircuitNode:
    def __init__(self):
        self.elements: List[CircuitElement] = []
        self.connections: List[Connection] = []
        self.subcircuits: List['CircuitNode'] = []

    def add_element(self, elem: CircuitElement):
        self.elements.append(elem)

    def add_connection(self, conn: Connection):
        self.connections.append(conn)

    def start_subcircuit(self) -> 'CircuitNode':
        sub = CircuitNode()
        self.subcircuits.append(sub)
        return sub

    def impedance(self, f: np.ndarray, param_dict: Dict[str, float]) -> np.ndarray:
        Z_list = []
        for elem in self.elements:
            if elem.type == ElementType.RESISTOR:
                R = param_dict.get(f"{elem.name}_R", elem.defaults[0])
                Z_list.append(R + 0j)
            elif elem.type == ElementType.CAPACITOR:
                C = param_dict.get(f"{elem.name}_C", elem.defaults[0])
                Z_list.append(1.0 / (1j * 2 * np.pi * f * C))
            elif elem.type == ElementType.INDUCTOR:
                L = param_dict.get(f"{elem.name}_L", elem.defaults[0])
                Z_list.append(1j * 2 * np.pi * f * L)
            elif elem.type == ElementType.CPE:
                Q = param_dict.get(f"{elem.name}_Q", elem.defaults[0])
                n = param_dict.get(f"{elem.name}_n", elem.defaults[1])
                Z_list.append(1.0 / (Q * (1j * 2 * np.pi * f) ** n))
            elif elem.type == ElementType.WARBURG:
                sigma = param_dict.get(f"{elem.name}_sigma", elem.defaults[0])
                omega = 2 * np.pi * f
                Z_list.append(sigma * (1 - 1j) / np.sqrt(omega + 1e-12))
            elif elem.type == ElementType.WARBURG_FINITE:
                Y0 = param_dict.get(f"{elem.name}_Y0", elem.defaults[0])
                B = param_dict.get(f"{elem.name}_B", elem.defaults[1])
                s = 1j * 2 * np.pi * f
                sqrt_s = np.sqrt(s + 1e-12)
                Z_list.append( np.tanh(B * sqrt_s) / (Y0 * sqrt_s) )

        for sub in self.subcircuits:
            Z_list.append(sub.impedance(f, param_dict))

        if not Z_list:
            return np.zeros_like(f, dtype=complex)

        total = Z_list[0]
        for i, conn in enumerate(self.connections[:len(Z_list)-1]):
            if conn == Connection.SERIES:
                total = total + Z_list[i+1]
            else:
                total = 1.0 / (1.0/total + 1.0/Z_list[i+1])
        return total

    def to_string(self) -> str:
        parts = []
        for i, elem in enumerate(self.elements):
            parts.append(elem.name)
            if i < len(self.connections):
                parts.append('—' if self.connections[i] == Connection.SERIES else '∥')
        for sub in self.subcircuits:
            sub_str = sub.to_string()
            if sub_str:
                parts.append(f"({sub_str})")
        return ' '.join(parts)

# ===================== 阻抗数据加载 =====================
def load_impedance_data(filepath):
    valid_lines = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            first_char = line.split()[0][0]
            if first_char.isdigit() or first_char == '-':
                valid_lines.append(line)
    if not valid_lines:
        raise ValueError("文件中没有找到有效数据行（以数字开头）")
    data_str = '\n'.join(valid_lines)
    df = pd.read_csv(io.StringIO(data_str), sep=None, engine='python', header=None,
                     skipinitialspace=True, dtype=str)
    df = df.apply(pd.to_numeric, errors='coerce').dropna()
    num_cols = df.shape[1]
    if num_cols == 3:
        freq = df.iloc[:, 0].values.astype(float)
        real = df.iloc[:, 1].values.astype(float)
        imag = df.iloc[:, 2].values.astype(float)
    elif num_cols == 5:
        freq = df.iloc[:, 0].values.astype(float)
        real = df.iloc[:, 1].values.astype(float)
        imag = df.iloc[:, 2].values.astype(float)
    else:
        raise ValueError(f"不支持的文件列数: {num_cols}")
    return freq, real, imag

# ===================== 预定义电路模型 =====================
def model_classic(f, R_s, R_ct, C_g, n_g, R_rec, C_mu, n_mu):
    f = np.asarray(f, dtype=float)
    omega = 2 * np.pi * f
    Z_CPE = lambda Q, n: 1.0 / (Q * (1j * omega) ** n)
    Z_ct = 1.0 / (1.0/R_ct + 1.0/Z_CPE(C_g, n_g))
    Z_rec = 1.0 / (1.0/R_rec + 1.0/Z_CPE(C_mu, n_mu))
    return R_s + Z_ct + Z_rec

def model_extended(f, R_s, R_ct, C_g, n_g, R_rec, C_mu, n_mu,
                   R_gb, C_gb, n_gb, sigma_W):
    f = np.asarray(f, dtype=float)
    omega = 2 * np.pi * f
    Z_CPE = lambda Q, n: 1.0 / (Q * (1j * omega) ** n)
    Z_ct = 1.0 / (1.0/R_ct + 1.0/Z_CPE(C_g, n_g))
    Z_rec = 1.0 / (1.0/R_rec + 1.0/Z_CPE(C_mu, n_mu))
    Z_W = sigma_W * (1 - 1j) / np.sqrt(omega + 1e-12)
    Z_rec_W = Z_rec + Z_W
    Z_gb = 1.0 / (1.0/R_gb + 1.0/Z_CPE(C_gb, n_gb))
    Z_mid = 1.0 / (1.0/Z_rec_W + 1.0/Z_gb)
    return R_s + Z_ct + Z_mid

MODELS = {
    "经典模型 (R_s + R_ct||CPE_g + R_rec||CPE_mu)": (
        model_classic,
        ['R_s', 'R_ct', 'C_g', 'n_g', 'R_rec', 'C_mu', 'n_mu'],
        ['Ω', 'Ω', 'F', '', 'Ω', 'F', '']
    ),
    "扩展模型 (经典 + 晶界支路 + Warburg)": (
        model_extended,
        ['R_s', 'R_ct', 'C_g', 'n_g', 'R_rec', 'C_mu', 'n_mu',
         'R_gb', 'C_gb', 'n_gb', 'sigma_W'],
        ['Ω', 'Ω', 'F', '', 'Ω', 'F', '', 'Ω', 'F', '', 'Ω·s⁻¹ᐟ²']
    ),
    "自定义模型": (None, [], [])
}

# ===================== 图形电路编辑器辅助类 =====================
class PortElement:
    def __init__(self, canvas, editor, x, y, port_id=None):
        self.canvas = canvas
        self.editor = editor
        self.id = port_id or f"PORT_{id(self)}"
        self.x = x
        self.y = y
        self.radius = 8
        self.draw()

    def draw(self):
        self.circle = self.canvas.create_oval(
            self.x - self.radius, self.y - self.radius,
            self.x + self.radius, self.y + self.radius,
            fill='yellow', outline='black', width=2, tags=('port', self.id)
        )
        self.terminal = self.canvas.create_oval(
            self.x - 3, self.y - 3, self.x + 3, self.y + 3,
            fill='red', outline='black', tags=('terminal', f'term_{self.id}_port')
        )
        self.text = self.canvas.create_text(
            self.x, self.y - self.radius - 5, text=self.id,
            font=('Arial', 8), tags=('port_text', self.id)
        )
        self.canvas.tag_bind(self.circle, '<Double-1>', self.on_double_click)
        self.canvas.tag_bind(self.text, '<Double-1>', self.on_double_click)

    def on_double_click(self, event):
        new_name = simpledialog.askstring("重命名端口", "输入新名称:", initialvalue=self.id)
        if new_name and new_name != self.id and new_name.strip():
            self.editor.rename_port(self.id, new_name.strip())

    def rename(self, new_id):
        old_id = self.id
        self.id = new_id
        # 更新画布上的 tags 和文本
        self.canvas.dtag(self.circle, old_id)
        self.canvas.addtag_withtag(new_id, self.circle)
        self.canvas.dtag(self.text, old_id)
        self.canvas.addtag_withtag(new_id, self.text)
        self.canvas.itemconfig(self.text, text=new_id)
        # 更新端子标签
        self.canvas.dtag(self.terminal, f'term_{old_id}_port')
        self.canvas.addtag_withtag(f'term_{new_id}_port', self.terminal)

    def move(self, dx, dy):
        self.x += dx
        self.y += dy
        self.canvas.move(self.circle, dx, dy)
        self.canvas.move(self.terminal, dx, dy)
        self.canvas.move(self.text, dx, dy)

    def move_to(self, x, y):
        dx = x - self.x
        dy = y - self.y
        self.move(dx, dy)

    def delete(self):
        self.canvas.delete(self.circle)
        self.canvas.delete(self.terminal)
        self.canvas.delete(self.text)

class CanvasElement:
    def __init__(self, canvas, editor, circuit_elem, x, y):
        self.canvas = canvas
        self.editor = editor
        self.circuit_elem = circuit_elem
        self.id = circuit_elem.name
        self.x = x
        self.y = y
        self.width = 60
        self.height = 30
        self.draw()

    def draw(self):
        self.rect = self.canvas.create_rectangle(
            self.x - self.width//2, self.y - self.height//2,
            self.x + self.width//2, self.y + self.height//2,
            fill='lightblue', outline='black', width=2, tags=('element', self.id)
        )
        self.label = self.canvas.create_text(
            self.x, self.y, text=self.circuit_elem.type.value,
            font=('Arial', 12, 'bold'), tags=('element', self.id)
        )
        self.name_text = self.canvas.create_text(
            self.x, self.y - self.height//2 - 8, text=self.id,
            font=('Arial', 8), tags=('element_name', self.id)
        )
        r = 4
        self.term_left = self.canvas.create_oval(
            self.x - self.width//2 - r, self.y - r,
            self.x - self.width//2 + r, self.y + r,
            fill='red', outline='black', tags=('terminal', f'term_{self.id}_left')
        )
        self.term_right = self.canvas.create_oval(
            self.x + self.width//2 - r, self.y - r,
            self.x + self.width//2 + r, self.y + r,
            fill='red', outline='black', tags=('terminal', f'term_{self.id}_right')
        )
        self.canvas.tag_bind(self.rect, '<Double-1>', self.on_double_click)
        self.canvas.tag_bind(self.name_text, '<Double-1>', self.on_double_click)

    def on_double_click(self, event):
        new_name = simpledialog.askstring("重命名元件", "输入新名称:", initialvalue=self.id)
        if new_name and new_name != self.id and new_name.strip():
            self.editor.rename_element(self.id, new_name.strip())

    def rename(self, new_id):
        old_id = self.id
        self.id = new_id
        self.circuit_elem.name = new_id
        # 更新画布上的 tags
        self.canvas.dtag(self.rect, old_id)
        self.canvas.addtag_withtag(new_id, self.rect)
        self.canvas.dtag(self.label, old_id)
        self.canvas.addtag_withtag(new_id, self.label)
        self.canvas.dtag(self.name_text, old_id)
        self.canvas.addtag_withtag(new_id, self.name_text)
        self.canvas.itemconfig(self.name_text, text=new_id)
        # 更新端子标签
        self.canvas.dtag(self.term_left, f'term_{old_id}_left')
        self.canvas.addtag_withtag(f'term_{new_id}_left', self.term_left)
        self.canvas.dtag(self.term_right, f'term_{old_id}_right')
        self.canvas.addtag_withtag(f'term_{new_id}_right', self.term_right)
        # 不需要调用 editor，因为 rename_element 已经处理

    def move(self, dx, dy):
        self.x += dx
        self.y += dy
        self.canvas.move(self.rect, dx, dy)
        self.canvas.move(self.label, dx, dy)
        self.canvas.move(self.name_text, dx, dy)
        self.canvas.move(self.term_left, dx, dy)
        self.canvas.move(self.term_right, dx, dy)

    def move_to(self, x, y):
        dx = x - self.x
        dy = y - self.y
        self.move(dx, dy)

    def delete(self):
        self.canvas.delete(self.rect)
        self.canvas.delete(self.label)
        self.canvas.delete(self.name_text)
        self.canvas.delete(self.term_left)
        self.canvas.delete(self.term_right)

class CanvasWire:
    def __init__(self, canvas, start_term, end_term):
        self.canvas = canvas
        self.start_term = start_term
        self.end_term = end_term
        self.tag = f"wire_{id(self)}"  # 唯一标签，用于精确删除
        self.line_id = None
        self.update_line()

    def update_line(self):
        start_coords = self.canvas.coords(self.start_term)
        end_coords = self.canvas.coords(self.end_term)
        if not start_coords or not end_coords:
            return
        start_center = ((start_coords[0] + start_coords[2])/2,
                        (start_coords[1] + start_coords[3])/2)
        end_center = ((end_coords[0] + end_coords[2])/2,
                      (end_coords[1] + end_coords[3])/2)
        if self.line_id is not None:
            self.canvas.coords(self.line_id,
                               start_center[0], start_center[1],
                               end_center[0], end_center[1])
        else:
            self.line_id = self.canvas.create_line(
                start_center[0], start_center[1],
                end_center[0], end_center[1],
                fill='black', width=2, tags=(self.tag,)
            )

    def delete(self):
        if self.line_id is not None:
            self.canvas.delete(self.line_id)
            self.line_id = None

# ===================== 图形电路编辑器 =====================
class GraphicalCircuitEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None, on_circuit_built=None):
        super().__init__(parent)
        self.on_update_callback = on_update_callback
        self.on_circuit_built = on_circuit_built
        self.elements = {}  # id -> CanvasElement
        self.ports = {}     # id -> PortElement
        self.wires = []     # 连线列表
        self.selected_obj = None
        self.drag_start = None
        self.drag_data = None
        self.connecting = False
        self.connect_start = None  # (term_id, obj_id, is_port)
        self.virtual_components = {}  # 虚拟元件用于电路解析

        self.elem_type_map = {
            'R': ElementType.RESISTOR,
            'C': ElementType.CAPACITOR,
            'L': ElementType.INDUCTOR,
            'Q': ElementType.CPE,
            'W': ElementType.WARBURG,
            'WF': ElementType.WARBURG_FINITE
        }

        self.create_widgets()
        self.setup_bindings()
        self.create_param_table()

    def create_widgets(self):
        lib_frame = ttk.LabelFrame(self, text="元件库", width=120)
        lib_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        lib_frame.pack_propagate(False)

        for et in ['R', 'C', 'L', 'Q', 'W', 'WF']:
            btn = tk.Button(lib_frame, text=et, width=3,
                            command=lambda t=et: self.add_element(t))
            btn.pack(pady=2)

        ttk.Label(lib_frame, text="端口:").pack(pady=(10,2))
        port_btn = tk.Button(lib_frame, text="⏺", width=3, command=self.add_port)
        port_btn.pack(pady=2)

        right_frame = ttk.Frame(self)
        right_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)

        canvas_frame = ttk.Frame(right_frame)
        canvas_frame.pack(expand=True, fill=tk.BOTH)

        self.canvas = tk.Canvas(canvas_frame, bg='white', width=800, height=300)
        self.canvas.pack(expand=True, fill=tk.BOTH)

        toolbar = ttk.Frame(right_frame)
        toolbar.pack(fill=tk.X)
        ttk.Button(toolbar, text="连线模式", command=self.start_connect_mode).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="选择模式", command=self.stop_connect_mode).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="删除选中", command=self.delete_selected).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="生成电路", command=self.build_circuit_node).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="清除全部", command=self.clear_all).pack(side=tk.LEFT, padx=2)

        self.mode_label = ttk.Label(toolbar, text="模式: 选择")
        self.mode_label.pack(side=tk.LEFT, padx=10)

    def create_param_table(self):
        table_frame = ttk.LabelFrame(self, text="元件参数设置")
        table_frame.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=True, padx=5, pady=5)

        columns = ('value', 'lower', 'upper', 'fix', 'unit')
        self.param_tree = ttk.Treeview(table_frame, columns=columns, height=6)
        self.param_tree.heading('#0', text='参数名')
        self.param_tree.heading('value', text='初始值')
        self.param_tree.heading('lower', text='下限')
        self.param_tree.heading('upper', text='上限')
        self.param_tree.heading('fix', text='固定')
        self.param_tree.heading('unit', text='单位')
        self.param_tree.column('#0', width=120)
        self.param_tree.column('value', width=100)
        self.param_tree.column('lower', width=100)
        self.param_tree.column('upper', width=100)
        self.param_tree.column('fix', width=50)
        self.param_tree.column('unit', width=80)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.param_tree.yview)
        self.param_tree.configure(yscrollcommand=vsb.set)
        self.param_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self.param_tree.bind('<Double-1>', self.edit_param_cell)
        self.param_vars = []

    def setup_bindings(self):
        self.canvas.bind('<Button-1>', self.on_canvas_click)
        self.canvas.bind('<B1-Motion>', self.on_canvas_drag)
        self.canvas.bind('<ButtonRelease-1>', self.on_canvas_release)

    def add_element(self, elem_type_str):
        elem_type = self.elem_type_map[elem_type_str]
        base = elem_type_str
        count = 1
        while f"{base}{count}" in self.elements:
            count += 1
        elem_id = f"{base}{count}"
        circuit_elem = CircuitElement(elem_type, elem_id)
        x = 200 + (len(self.elements) % 5) * 80
        y = 150 + (len(self.elements) // 5) * 60
        elem = CanvasElement(self.canvas, self, circuit_elem, x, y)
        self.elements[elem_id] = elem
        self.update_param_table()
        if self.on_update_callback:
            self.on_update_callback()

    def add_port(self):
        count = len(self.ports) + 1
        port_id = f"PORT{count}"
        x = 200 + (len(self.elements) % 5) * 80
        y = 150 + (len(self.elements) // 5) * 60
        port = PortElement(self.canvas, self, x, y, port_id)
        self.ports[port_id] = port
        if self.on_update_callback:
            self.on_update_callback()

    def _get_id_from_term(self, term):
        """从端子标签中提取元件/端口ID，格式 term_{id}_side"""
        parts = term.split('_')
        if len(parts) >= 3:
            return parts[1]
        return None

    def rename_element(self, old_id, new_id):
        if new_id in self.elements or new_id in self.ports:
            messagebox.showerror("错误", "名称已存在，请使用其他名称")
            return
        elem = self.elements.pop(old_id)
        elem.rename(new_id)
        self.elements[new_id] = elem
        # 更新连线中的旧ID引用
        self.update_wires_after_rename(old_id, new_id)
        self.update_param_table()
        if self.on_update_callback:
            self.on_update_callback()

    def rename_port(self, old_id, new_id):
        if new_id in self.elements or new_id in self.ports:
            messagebox.showerror("错误", "名称已存在，请使用其他名称")
            return
        port = self.ports.pop(old_id)
        port.rename(new_id)
        self.ports[new_id] = port
        # 端口也可能有连线，需要更新
        self.update_wires_after_rename(old_id, new_id)
        # 端口没有参数表，无需更新

    def update_wires_after_rename(self, old_id, new_id):
        for wire in self.wires:
            if old_id in wire.start_term:
                parts = wire.start_term.split('_')
                side = parts[-1]
                wire.start_term = f"term_{new_id}_{side}"
            if old_id in wire.end_term:
                parts = wire.end_term.split('_')
                side = parts[-1]
                wire.end_term = f"term_{new_id}_{side}"
            wire.update_line()

    def on_canvas_click(self, event):
        items = self.canvas.find_closest(event.x, event.y)
        if not items:
            self.deselect_all()
            return
        item = items[0]
        tags = self.canvas.gettags(item)

        if self.connecting:
            if any(tag.startswith('term_') for tag in tags):
                self.handle_terminal_click(item, tags, event)
            return

        if 'element' in tags:
            for tag in tags:
                if tag in self.elements:
                    self.select_object(self.elements[tag])
                    self.drag_start = (event.x, event.y)
                    self.drag_data = (self.elements[tag].x, self.elements[tag].y)
                    return
        elif 'port' in tags:
            for tag in tags:
                if tag in self.ports:
                    self.select_object(self.ports[tag])
                    self.drag_start = (event.x, event.y)
                    self.drag_data = (self.ports[tag].x, self.ports[tag].y)
                    return
        else:
            self.deselect_all()

    def select_object(self, obj):
        self.deselect_all()
        self.selected_obj = obj
        if isinstance(obj, CanvasElement):
            self.canvas.itemconfig(obj.rect, outline='red')
        elif isinstance(obj, PortElement):
            self.canvas.itemconfig(obj.circle, outline='red')

    def deselect_all(self):
        if self.selected_obj:
            if isinstance(self.selected_obj, CanvasElement):
                self.canvas.itemconfig(self.selected_obj.rect, outline='black')
            elif isinstance(self.selected_obj, PortElement):
                self.canvas.itemconfig(self.selected_obj.circle, outline='black')
            self.selected_obj = None
        self.drag_start = None
        self.drag_data = None

    def on_canvas_drag(self, event):
        if self.connecting or not self.selected_obj:
            return
        new_x = self.drag_data[0] + (event.x - self.drag_start[0])
        new_y = self.drag_data[1] + (event.y - self.drag_start[1])
        self.selected_obj.move_to(new_x, new_y)
        self.update_all_wires()
        self.canvas.update()

    def on_canvas_release(self, event):
        if not self.connecting:
            self.drag_start = None
            self.drag_data = None

    def handle_terminal_click(self, item, tags, event):
        term_id = None
        for tag in tags:
            if tag.startswith('term_'):
                term_id = tag
                break
        if not term_id:
            return
        parts = term_id.split('_')
        if len(parts) < 3:
            return
        obj_id = parts[1]
        side = parts[2]
        is_port = (obj_id in self.ports)

        if self.connect_start is None:
            self.connect_start = (term_id, obj_id, is_port)
            self.canvas.itemconfig(item, fill='green')
        else:
            start_term, start_obj, start_is_port = self.connect_start
            if start_obj == obj_id and (not is_port or start_is_port == is_port):
                messagebox.showwarning("连线错误", "不能在同一端子连线")
                self.reset_connect()
                return
            wire = CanvasWire(self.canvas, start_term, term_id)
            self.wires.append(wire)
            self.canvas.itemconfig(start_term, fill='red')
            self.canvas.itemconfig(item, fill='red')
            self.connect_start = None
            if self.on_update_callback:
                self.on_update_callback()

    def start_connect_mode(self):
        self.connecting = True
        self.mode_label.config(text="模式: 连线 (点击端子)")
        self.reset_connect()

    def stop_connect_mode(self):
        self.connecting = False
        self.mode_label.config(text="模式: 选择")
        self.reset_connect()

    def reset_connect(self):
        if self.connect_start:
            self.canvas.itemconfig(self.connect_start[0], fill='red')
            self.connect_start = None

    def delete_selected(self):
        if not self.selected_obj:
            messagebox.showinfo("提示", "请先选中一个元件或端口")
            return

        obj_id = self.selected_obj.id

        # 删除元件图形
        self.selected_obj.delete()

        # 从字典中移除元件
        if isinstance(self.selected_obj, CanvasElement):
            del self.elements[obj_id]
        elif isinstance(self.selected_obj, PortElement):
            del self.ports[obj_id]

        # 收集需要删除的连线（基于正确的 ID 匹配）
        wires_to_remove = []
        for wire in self.wires:
            start_id = self._get_id_from_term(wire.start_term)
            end_id = self._get_id_from_term(wire.end_term)
            if start_id == obj_id or end_id == obj_id:
                wires_to_remove.append(wire)

        # 删除这些连线（从画布和列表）
        for wire in wires_to_remove:
            wire.delete()          # 删除画布线条
            self.wires.remove(wire)  # 从列表中移除

        self.selected_obj = None
        self.update_param_table()
        self.canvas.update()       # 强制刷新画布

        if self.on_update_callback:
            self.on_update_callback()

    def clear_all(self):
        for elem in list(self.elements.values()):
            elem.delete()
        self.elements.clear()
        for port in list(self.ports.values()):
            port.delete()
        self.ports.clear()
        for wire in self.wires:
            wire.delete()
        self.wires.clear()
        self.selected_obj = None
        self.connect_start = None
        self.connecting = False
        self.mode_label.config(text="模式: 选择")
        self.update_param_table()
        if self.on_update_callback:
            self.on_update_callback()

    def update_all_wires(self):
        for wire in self.wires:
            wire.update_line()

    def update_param_table(self):
        for row in self.param_tree.get_children():
            self.param_tree.delete(row)
        self.param_vars = []
        for elem_id, elem in self.elements.items():
            ce = elem.circuit_elem
            for i, pname in enumerate(ce.params):
                full_name = f"{elem_id}_{pname}"
                default = ce.defaults[i]
                bounds = ce.bounds[i]
                unit = ce.units[i]
                low, high = bounds
                val_var = tk.StringVar(value=str(default))
                low_var = tk.StringVar(value=str(low))
                high_var = tk.StringVar(value=str(high))
                fix_var = tk.BooleanVar(value=False)
                self.param_vars.append((full_name, val_var, low_var, high_var, fix_var, unit))
                self.param_tree.insert('', 'end', text=full_name,
                                       values=(val_var.get(), low_var.get(), high_var.get(), '', unit))

    def edit_param_cell(self, event):
        item = self.param_tree.selection()[0]
        col = self.param_tree.identify_column(event.x)
        col_index = int(col.replace('#', '')) - 1
        row_index = self.param_tree.index(item)

        if col_index == 3:
            current = self.param_tree.set(item, 'fix')
            new = '' if current == '✓' else '✓'
            self.param_tree.set(item, 'fix', new)
            self.param_vars[row_index][4].set(new == '✓')
        elif col_index in (0,1,2):
            x, y, w, h = self.param_tree.bbox(item, column=col)
            value = self.param_tree.set(item, col)
            entry = ttk.Entry(self.param_tree)
            entry.place(x=x, y=y, width=w, height=h)
            entry.insert(0, value)
            entry.focus()
            def save_edit(ev):
                new_val = entry.get()
                self.param_tree.set(item, col, new_val)
                entry.destroy()
                self.param_vars[row_index][col_index].set(new_val)
            entry.bind('<Return>', save_edit)
            entry.bind('<FocusOut>', save_edit)

    # ---------- 电路解析算法 ----------
    def build_circuit_node(self) -> CircuitNode:
        parent = {}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[ry] = rx

        # 初始化所有端子
        for elem_id in self.elements:
            parent[f"term_{elem_id}_left"] = f"term_{elem_id}_left"
            parent[f"term_{elem_id}_right"] = f"term_{elem_id}_right"
        for port_id in self.ports:
            parent[f"term_{port_id}_port"] = f"term_{port_id}_port"

        # 合并由连线连接的端子
        for wire in self.wires:
            if wire.start_term in parent and wire.end_term in parent:
                union(wire.start_term, wire.end_term)

        elem_terminals = {}
        for elem_id in self.elements:
            left = find(f"term_{elem_id}_left")
            right = find(f"term_{elem_id}_right")
            elem_terminals[elem_id] = (left, right)

        port_nodes = set()
        for port_id in self.ports:
            node = find(f"term_{port_id}_port")
            port_nodes.add(node)

        if len(port_nodes) != 2:
            messagebox.showerror("错误", f"电路必须有且只有两个端口节点，当前找到 {len(port_nodes)} 个。")
            return CircuitNode()

        all_nodes = set()
        for left, right in elem_terminals.values():
            all_nodes.add(left)
            all_nodes.add(right)
        for node in port_nodes:
            all_nodes.add(node)

        edges = {}
        for elem_id, (l, r) in elem_terminals.items():
            key = (min(l, r), max(l, r))
            edges.setdefault(key, []).append(elem_id)

        # 调试：打印节点-边图
        print("\n=== 电路解析信息 ===")
        print("节点列表:", all_nodes)
        print("边信息 (节点对 -> 元件列表):")
        for (n1, n2), elems in edges.items():
            print(f"  {n1} <-> {n2} : {elems}")
        print("端口节点:", port_nodes)
        print("==================\n")

        self.virtual_components.clear()

        def reduce_graph(nodes, edges):
            print("\n--- reduce_graph 迭代 ---")
            print("节点:", nodes)
            print("边:")
            for (n1,n2), elems in edges.items():
                print(f"  {n1} <-> {n2}: {elems}")
            print("端口节点:", port_nodes)

            # 基础情况：只剩两个节点，合并所有边为并联
            if len(nodes) == 2:
                all_elems = []
                for elems in edges.values():
                    all_elems.extend(elems)
                node = CircuitNode()
                for eid in all_elems:
                    if eid in self.virtual_components:
                        node.subcircuits.append(self.virtual_components[eid])
                    else:
                        node.add_element(self.elements[eid].circuit_elem)
                for i in range(len(all_elems)-1):
                    node.add_connection(Connection.PARALLEL)
                return node

            # 1. 检查并联：同一对节点之间有多条边
            for (n1, n2), elems in edges.items():
                if len(elems) > 1:
                    # 合并并联组
                    parallel_node = CircuitNode()
                    for eid in elems:
                        if eid in self.virtual_components:
                            parallel_node.subcircuits.append(self.virtual_components[eid])
                        else:
                            parallel_node.add_element(self.elements[eid].circuit_elem)
                    for i in range(len(elems)-1):
                        parallel_node.add_connection(Connection.PARALLEL)
                    v_id = f"P_{n1}_{n2}_{len(self.virtual_components)}"
                    self.virtual_components[v_id] = parallel_node
                    # 更新边集：将该对节点间的边替换为单个虚拟元件
                    new_edges = {}
                    for (nn1, nn2), ee in edges.items():
                        if (nn1, nn2) != (n1, n2):
                            new_edges[(min(nn1,nn2), max(nn1,nn2))] = ee
                    new_edges[(min(n1,n2), max(n1,n2))] = [v_id]
                    print("执行并联收缩")
                    return reduce_graph(nodes, new_edges)

            # 2. 检查串联：寻找度数为2的节点（允许端口节点）
            node_degree = {node: 0 for node in nodes}
            for (n1, n2), elems in edges.items():
                node_degree[n1] += len(elems)
                node_degree[n2] += len(elems)
            for node in nodes:
                if node_degree[node] == 2:
                    # 找到连接此节点的两条边
                    conn_edges = []
                    for (n1, n2), elems in edges.items():
                        if n1 == node or n2 == node:
                            conn_edges.append(((n1, n2), elems))
                    if len(conn_edges) != 2:
                        continue
                    e1, e2 = conn_edges
                    # 获取另一端节点
                    other1 = e1[0][0] if e1[0][1] == node else e1[0][1]
                    other2 = e2[0][0] if e2[0][1] == node else e2[0][1]
                    # 创建串联组
                    series_node = CircuitNode()
                    # 处理第一条边上的元件
                    left_sub = CircuitNode()
                    for eid in e1[1]:
                        if eid in self.virtual_components:
                            left_sub.subcircuits.append(self.virtual_components[eid])
                        else:
                            left_sub.add_element(self.elements[eid].circuit_elem)
                    if len(e1[1]) > 1:
                        for i in range(len(e1[1])-1):
                            left_sub.add_connection(Connection.PARALLEL)
                    # 处理第二条边上的元件
                    right_sub = CircuitNode()
                    for eid in e2[1]:
                        if eid in self.virtual_components:
                            right_sub.subcircuits.append(self.virtual_components[eid])
                        else:
                            right_sub.add_element(self.elements[eid].circuit_elem)
                    if len(e2[1]) > 1:
                        for i in range(len(e2[1])-1):
                            right_sub.add_connection(Connection.PARALLEL)
                    # 串联组合
                    series_node.subcircuits.append(left_sub)
                    series_node.add_connection(Connection.SERIES)
                    series_node.subcircuits.append(right_sub)
                    v_id = f"S_{node}_{len(self.virtual_components)}"
                    self.virtual_components[v_id] = series_node
                    # 更新边集：移除两条旧边，添加新边
                    new_edges = {}
                    for (n1, n2), elems in edges.items():
                        if (n1, n2) not in [e1[0], e2[0]]:
                            new_edges[(min(n1,n2), max(n1,n2))] = elems
                    new_key = (min(other1, other2), max(other1, other2))
                    # 如果新边与现有边重复，则需要合并（并联）
                    if new_key in new_edges:
                        new_edges[new_key].append(v_id)
                    else:
                        new_edges[new_key] = [v_id]
                    new_nodes = set(nodes)
                    new_nodes.remove(node)
                    print("执行串联收缩，移除节点", node)
                    return reduce_graph(new_nodes, new_edges)

            raise ValueError("电路包含非串并联结构或无法解析")

        try:
            root = reduce_graph(all_nodes, edges)
            messagebox.showinfo("成功", "电路解析成功")
            if self.on_circuit_built:
                self.on_circuit_built(root)
            return root
        except Exception as e:
            messagebox.showerror("解析失败", str(e))
            return CircuitNode()

    def get_circuit_node(self) -> CircuitNode:
        return self.build_circuit_node()
    
    def save_to_dict(self):
        """保存完整图形状态：元件、位置、参数、连线"""
        # 保存元件信息（包括位置）
        elements_dict = {}
        for elem_id, elem in self.elements.items():
            elements_dict[elem_id] = {
                'name': elem_id,
                'type': elem.circuit_elem.type.value,
                'x': elem.x,
                'y': elem.y
            }
        # 保存端口信息
        ports_dict = {}
        for port_id, port in self.ports.items():
            ports_dict[port_id] = {
                'name': port_id,
                'x': port.x,
                'y': port.y
            }
        # 保存连线
        wires_list = []
        for wire in self.wires:
            wires_list.append({
                'start': wire.start_term,
                'end': wire.end_term
            })
        # 保存参数
        param_dict = {}
        for full_name, val_var, low_var, high_var, fix_var, unit in self.param_vars:
            param_dict[full_name] = {
                'value': float(val_var.get()),
                'lower': float(low_var.get()),
                'upper': float(high_var.get()),
                'fixed': fix_var.get()
            }
        return {
            'elements': elements_dict,
            'ports': ports_dict,
            'wires': wires_list,
            'parameters': param_dict
        }

    def load_from_dict(self, data):
        """从字典加载完整图形状态"""
        self.clear_all()
        # 重建元件
        for elem_id, info in data['elements'].items():
            elem_type = ElementType(info['type'])
            circuit_elem = CircuitElement(elem_type, elem_id)
            canvas_elem = CanvasElement(self.canvas, self, circuit_elem, info['x'], info['y'])
            self.elements[elem_id] = canvas_elem
        # 重建端口
        for port_id, info in data['ports'].items():
            port = PortElement(self.canvas, self, info['x'], info['y'], port_id)
            self.ports[port_id] = port
        # 重建连线
        for wire_info in data['wires']:
            wire = CanvasWire(self.canvas, wire_info['start'], wire_info['end'])
            self.wires.append(wire)
        # 恢复参数表格
        param_dict = data.get('parameters', {})
        self.param_vars.clear()
        for row in self.param_tree.get_children():
            self.param_tree.delete(row)
        # 从元件生成参数变量
        for elem_id, elem in self.elements.items():
            ce = elem.circuit_elem
            for i, pname in enumerate(ce.params):
                full_name = f"{elem_id}_{pname}"
                default = ce.defaults[i]
                bounds = ce.bounds[i]
                unit = ce.units[i]
                low, high = bounds
                if full_name in param_dict:
                    saved = param_dict[full_name]
                    val = saved['value']
                    low = saved['lower']
                    high = saved['upper']
                    fix = saved['fixed']
                else:
                    val = default
                    fix = False
                val_var = tk.StringVar(value=str(val))
                low_var = tk.StringVar(value=str(low))
                high_var = tk.StringVar(value=str(high))
                fix_var = tk.BooleanVar(value=fix)
                self.param_vars.append((full_name, val_var, low_var, high_var, fix_var, unit))
                self.param_tree.insert('', 'end', text=full_name,
                                       values=(val_var.get(), low_var.get(), high_var.get(), '', unit))
        self.update_all_wires()
        if self.on_update_callback:
            self.on_update_callback()

# ===================== 文本电路编辑器（第一阶段）=====================
class CircuitEditor(tk.Frame):
    def __init__(self, parent, on_update_callback=None):
        super().__init__(parent, relief=tk.GROOVE, bd=2)
        self.on_update_callback = on_update_callback
        self.root_node = CircuitNode()
        self.node_stack = [self.root_node]
        self.current_node = self.root_node

        self.create_widgets()
        self.create_param_table()
        self.update_display()
        self.update_param_table()

    def create_widgets(self):
        toolbar = ttk.Frame(self)
        toolbar.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(toolbar, text="元件:").pack(side=tk.LEFT, padx=2)
        for elem_type in ['R', 'C', 'L', 'Q', 'W', 'WF']:
            btn = ttk.Button(toolbar, text=elem_type,
                             command=lambda t=elem_type: self.add_element(t))
            btn.pack(side=tk.LEFT, padx=2)

        ttk.Label(toolbar, text="连接:").pack(side=tk.LEFT, padx=(10,2))
        ttk.Button(toolbar, text="串联", command=lambda: self.add_connection(Connection.SERIES)).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text="并联", command=lambda: self.add_connection(Connection.PARALLEL)).pack(side=tk.LEFT, padx=2)

        ttk.Label(toolbar, text="分组:").pack(side=tk.LEFT, padx=(10,2))
        ttk.Button(toolbar, text=" ( ", command=self.start_group).pack(side=tk.LEFT, padx=2)
        ttk.Button(toolbar, text=" ) ", command=self.end_group).pack(side=tk.LEFT, padx=2)

        ttk.Button(toolbar, text="清除", command=self.clear_circuit).pack(side=tk.LEFT, padx=(10,2))

        self.display = tk.Text(self, height=4, wrap=tk.WORD, font=('Courier', 10))
        self.display.pack(fill=tk.X, padx=5, pady=5)
        self.display.config(state=tk.DISABLED)

        self.status_label = ttk.Label(self, text="当前层级: 根节点", foreground='blue')
        self.status_label.pack(anchor=tk.W, padx=5, pady=2)

    def create_param_table(self):
        table_frame = ttk.LabelFrame(self, text="元件参数设置")
        table_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        columns = ('value', 'lower', 'upper', 'fix', 'unit')
        self.param_tree = ttk.Treeview(table_frame, columns=columns, height=8)
        self.param_tree.heading('#0', text='参数名')
        self.param_tree.heading('value', text='初始值')
        self.param_tree.heading('lower', text='下限')
        self.param_tree.heading('upper', text='上限')
        self.param_tree.heading('fix', text='固定')
        self.param_tree.heading('unit', text='单位')
        self.param_tree.column('#0', width=120)
        self.param_tree.column('value', width=100)
        self.param_tree.column('lower', width=100)
        self.param_tree.column('upper', width=100)
        self.param_tree.column('fix', width=50)
        self.param_tree.column('unit', width=80)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.param_tree.yview)
        self.param_tree.configure(yscrollcommand=vsb.set)
        self.param_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)

        self.param_tree.bind('<Double-1>', self.edit_cell)
        self.param_vars = []

    def add_element(self, elem_type_str):
        elem_map = {'R': ElementType.RESISTOR, 'C': ElementType.CAPACITOR,
                    'L': ElementType.INDUCTOR, 'Q': ElementType.CPE,
                    'W': ElementType.WARBURG, 'WF': ElementType.WARBURG_FINITE}
        elem_type = elem_map[elem_type_str]
        count = 1
        base = elem_type_str
        existing = self.get_all_element_names()
        while f"{base}{count}" in existing:
            count += 1
        name = f"{base}{count}"
        elem = CircuitElement(elem_type, name)
        self.current_node.add_element(elem)
        self.update_display()
        self.update_param_table()
        if self.on_update_callback:
            self.on_update_callback()

    def add_connection(self, conn_type):
        if len(self.current_node.elements) == 0:
            messagebox.showwarning("警告", "请先添加元件再添加连接符。")
            return
        if len(self.current_node.connections) >= len(self.current_node.elements):
            messagebox.showwarning("警告", "连接符数量不能超过元件数量。")
            return
        self.current_node.add_connection(conn_type)
        self.update_display()
        self.update_param_table()
        if self.on_update_callback:
            self.on_update_callback()

    def start_group(self):
        sub = self.current_node.start_subcircuit()
        self.node_stack.append(sub)
        self.current_node = sub
        self.update_status()
        self.update_display()

    def end_group(self):
        if len(self.node_stack) > 1:
            self.node_stack.pop()
            self.current_node = self.node_stack[-1]
        else:
            messagebox.showwarning("警告", "已在根节点，无法结束分组。")
        self.update_status()
        self.update_display()

    def clear_circuit(self):
        self.root_node = CircuitNode()
        self.node_stack = [self.root_node]
        self.current_node = self.root_node
        self.update_display()
        self.update_param_table()
        self.update_status()
        if self.on_update_callback:
            self.on_update_callback()

    def get_all_element_names(self) -> List[str]:
        names = []
        def collect(node):
            for elem in node.elements:
                names.append(elem.name)
            for sub in node.subcircuits:
                collect(sub)
        collect(self.root_node)
        return names

    def get_all_parameters(self) -> List[Tuple[str, str, float, Tuple, str]]:
        params = []
        def collect(node):
            for elem in node.elements:
                for i, pname in enumerate(elem.params):
                    full = f"{elem.name}_{pname}"
                    params.append((full, elem.type.value, elem.defaults[i], elem.bounds[i], elem.units[i]))
            for sub in node.subcircuits:
                collect(sub)
        collect(self.root_node)
        return params

    def update_display(self):
        s = self.root_node.to_string()
        self.display.config(state=tk.NORMAL)
        self.display.delete(1.0, tk.END)
        self.display.insert(1.0, s if s else "空电路")
        self.display.config(state=tk.DISABLED)

    def update_status(self):
        level = len(self.node_stack) - 1
        self.status_label.config(text=f"当前层级: {'根节点' if level==0 else f'子电路层级 {level}'}")

    def update_param_table(self):
        for row in self.param_tree.get_children():
            self.param_tree.delete(row)
        self.param_vars = []
        for full, etype, default, bounds, unit in self.get_all_parameters():
            low, high = bounds
            val_var = tk.StringVar(value=str(default))
            low_var = tk.StringVar(value=str(low))
            high_var = tk.StringVar(value=str(high))
            fix_var = tk.BooleanVar(value=False)
            self.param_vars.append((full, val_var, low_var, high_var, fix_var, unit))
            self.param_tree.insert('', 'end', text=full,
                                   values=(val_var.get(), low_var.get(), high_var.get(), '', unit))

    def edit_cell(self, event):
        item = self.param_tree.selection()[0]
        col = self.param_tree.identify_column(event.x)
        col_index = int(col.replace('#', '')) - 1
        row_index = self.param_tree.index(item)

        if col_index == 3:
            current = self.param_tree.set(item, 'fix')
            new = '' if current == '✓' else '✓'
            self.param_tree.set(item, 'fix', new)
            self.param_vars[row_index][4].set(new == '✓')
        elif col_index in (0,1,2):
            x, y, w, h = self.param_tree.bbox(item, column=col)
            value = self.param_tree.set(item, col)
            entry = ttk.Entry(self.param_tree)
            entry.place(x=x, y=y, width=w, height=h)
            entry.insert(0, value)
            entry.focus()
            def save_edit(ev):
                new_val = entry.get()
                self.param_tree.set(item, col, new_val)
                entry.destroy()
                self.param_vars[row_index][col_index].set(new_val)
            entry.bind('<Return>', save_edit)
            entry.bind('<FocusOut>', save_edit)

    def get_circuit_node(self):
        return self.root_node

    def set_circuit_node(self, node: CircuitNode):
        """外部设置电路节点，用于同步图形电路"""
        self.root_node = node
        self.node_stack = [self.root_node]
        self.current_node = self.root_node
        self.update_display()
        self.update_param_table()
        self.update_status()
        
    def save_to_dict(self):
        """将当前电路保存为字典"""
        param_dict = {}
        for full_name, val_var, low_var, high_var, fix_var, unit in self.param_vars:
            param_dict[full_name] = {
                'value': float(val_var.get()),
                'lower': float(low_var.get()),
                'upper': float(high_var.get()),
                'fixed': fix_var.get()
            }
        def node_to_dict(node):
            elements = []
            for elem in node.elements:
                elements.append({
                    'name': elem.name,
                    'type': elem.type.value
                })
            connections = [conn.value for conn in node.connections]
            subcircuits = [node_to_dict(sub) for sub in node.subcircuits]
            return {
                'elements': elements,
                'connections': connections,
                'subcircuits': subcircuits
            }
        circuit_dict = node_to_dict(self.root_node)
        return {
            'circuit': circuit_dict,
            'parameters': param_dict
        }

    def load_from_dict(self, data):
        """从字典加载电路"""
        def dict_to_node(d):
            node = CircuitNode()
            for elem_info in d['elements']:
                elem_type = ElementType(elem_info['type'])
                elem = CircuitElement(elem_type, elem_info['name'])
                node.add_element(elem)
            for conn_str in d['connections']:
                node.add_connection(Connection(conn_str))
            for sub_dict in d['subcircuits']:
                node.subcircuits.append(dict_to_node(sub_dict))
            return node
        self.root_node = dict_to_node(data['circuit'])
        self.node_stack = [self.root_node]
        self.current_node = self.root_node
        self.update_display()
        # 恢复参数表格
        param_dict = data.get('parameters', {})
        self.param_vars.clear()
        for row in self.param_tree.get_children():
            self.param_tree.delete(row)
        for full_name, default_info in self._generate_default_params():  # 需要辅助方法
            # 简化：重新生成所有参数
            pass
        # 由于文本编辑器的参数表格与元件一一对应，我们可以遍历 root_node 生成
        self.param_vars = []
        for full_name, etype, default, bounds, unit in self.get_all_parameters():
            low, high = bounds
            if full_name in param_dict:
                saved = param_dict[full_name]
                val = saved['value']
                low = saved['lower']
                high = saved['upper']
                fix = saved['fixed']
            else:
                val = default
                fix = False
            val_var = tk.StringVar(value=str(val))
            low_var = tk.StringVar(value=str(low))
            high_var = tk.StringVar(value=str(high))
            fix_var = tk.BooleanVar(value=fix)
            self.param_vars.append((full_name, val_var, low_var, high_var, fix_var, unit))
            self.param_tree.insert('', 'end', text=full_name,
                                   values=(val_var.get(), low_var.get(), high_var.get(), '', unit))
        if self.on_update_callback:
            self.on_update_callback()

# ===================== 主应用程序 =====================
class ImpedanceFitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("阻抗拟合工具")
        self.root.geometry("1400x900")          # 降低初始高度，便于1k屏
        self.root.minsize(1200, 700)            # 允许用户手动缩放

        self.freq = None
        self.Z_exp = None
        self.fit_result = None
        self.pcov = None

        self.maxfev_var = tk.StringVar(value="10000")
        self.method_var = tk.StringVar(value="trf")
        self.weight_method_var = tk.StringVar(value="Data-Modulus")

        self.create_widgets()
        self.set_preset_model("经典模型 (R_s + R_ct||CPE_g + R_rec||CPE_mu)")

        self.current_editor = None
        self._special_warning = False
        self.region_selecting = False
        self.region_ax = None          # 当前选择的轴（Nyquist轴）
        self.region_start = None       # 起始点坐标 (x, y)
        self.region_rect = None        # 矩形图形对象
        self.region_cid_press = None   # 事件ID
        self.region_cid_release = None
        self.region_cid_motion = None
        self.highlight_indices = None
        self.orig_xlim = None  # 保存Bode图原始x轴范围
        self._highlight_points = None  # 用于存储高亮点的散点图对象
        self.data_sets = {}          # 文件名 -> (freq, Z_exp)
        self.current_data_name = None # 当前选中的数据名
        self.data_colors = ['blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 1. 文件选择
        file_frame = ttk.LabelFrame(main_frame, text="1. 数据文件", padding=5)
        file_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(file_frame, text="加载文件", command=self.load_multiple_files).grid(row=0, column=0, padx=5)
        ttk.Button(file_frame, text="移除当前", command=self.remove_current_data).grid(row=0, column=1, padx=5)
        ttk.Button(file_frame, text="清空全部", command=self.clear_all_data).grid(row=0, column=2, padx=5)

        self.data_selector = ttk.Combobox(file_frame, values=[], state='readonly', width=25)
        self.data_selector.grid(row=0, column=3, padx=5)
        self.data_selector.bind('<<ComboboxSelected>>', self.on_data_selected)

        self.file_label = ttk.Label(file_frame, text="未加载文件")
        self.file_label.grid(row=0, column=4, padx=5, sticky=tk.W)

        file_frame.columnconfigure(4, weight=1)

        # 2. 模型选择
        model_frame = ttk.LabelFrame(main_frame, text="2. 等效电路模型", padding=5)
        model_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        ttk.Label(model_frame, text="选择模型:").grid(row=0, column=0, padx=5)
        self.model_combo = ttk.Combobox(model_frame, values=list(MODELS.keys()),
                                        state="readonly", width=50)
        self.model_combo.grid(row=0, column=1, padx=5)
        self.model_combo.bind("<<ComboboxSelected>>", self.on_model_change)
        self.model_combo.set("经典模型 (R_s + R_ct||CPE_g + R_rec||CPE_mu)")

        # 3. 拟合设置
        opt_frame = ttk.LabelFrame(main_frame, text="3. 拟合设置", padding=5)
        opt_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Label(opt_frame, text="迭代次数 (maxfev):").grid(row=0, column=0, padx=5, sticky=tk.W)
        ttk.Entry(opt_frame, textvariable=self.maxfev_var, width=12).grid(row=0, column=1, padx=5, sticky=tk.W)

        ttk.Label(opt_frame, text="优化方法:").grid(row=0, column=2, padx=15, sticky=tk.W)
        method_combo = ttk.Combobox(opt_frame, textvariable=self.method_var,
                                    values=['trf', 'dogbox', 'lm'], state="readonly", width=10)
        method_combo.grid(row=0, column=3, padx=5, sticky=tk.W)
        ttk.Label(opt_frame, text="(trf:信赖域, dogbox:狗腿, lm:无边界)").grid(row=0, column=4, padx=10)

        ttk.Label(opt_frame, text="权重方法:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        weight_combo = ttk.Combobox(opt_frame, textvariable=self.weight_method_var,
                                    values=[
                                        'Unit Weighting',
                                        'Data-Proportional',
                                        'Data-Modulus',
                                        'Data-Special',
                                        'Calc-Proportional',
                                        'Calc-Modulus',
                                        'Calc-Special'
                                    ], state="readonly", width=20)
        weight_combo.grid(row=1, column=1, columnspan=3, padx=5, pady=5, sticky=tk.W)

        # 4. 左侧 Notebook（三个标签页）
        left_notebook = ttk.Notebook(main_frame)
        left_notebook.grid(row=3, column=0, sticky=(tk.N, tk.W, tk.E, tk.S), padx=5)
        left_notebook.bind('<<NotebookTabChanged>>', self.on_tab_changed)

        # 标签页1：预定义模型参数
        self.preset_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.preset_frame, text="预定义模型参数")
        self.create_preset_param_widgets(self.preset_frame)

        # 标签页2：图形电路编辑器
        self.graph_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.graph_frame, text="图形电路编辑器")
        self.graph_editor = GraphicalCircuitEditor(
            self.graph_frame,
            on_update_callback=self.on_graph_update,
            on_circuit_built=self.on_graph_circuit_built
        )
        self.graph_editor.pack(fill=tk.BOTH, expand=True)

        # 标签页3：文本电路编辑器
        self.text_frame = ttk.Frame(left_notebook)
        left_notebook.add(self.text_frame, text="文本电路编辑器")
        self.text_editor = CircuitEditor(self.text_frame, on_update_callback=self.on_text_update)
        self.text_editor.pack(fill=tk.BOTH, expand=True)

        self.left_notebook = left_notebook

        # 全局按钮框架
        btn_frame = ttk.Frame(main_frame)
        btn_frame.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=5)
        ttk.Button(btn_frame, text="运行拟合", command=self.run_fit).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="应用结果到初始值", command=self.apply_result_to_initial).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="导出结果", command=self.export_results).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="显示残差图", command=self.show_residual_window).pack(side=tk.LEFT, padx=5)
        # 新增保存/加载模板按钮
        ttk.Button(btn_frame, text="保存模板", command=self.save_template).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="加载模板", command=self.load_template).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="区域预拟合", command=self.start_region_select).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="模型模拟", command=self.run_simulation).pack(side=tk.LEFT, padx=5)

        # 右侧绘图区
        plot_frame = ttk.LabelFrame(main_frame, text="5. Fitted", padding=5)
        plot_frame.grid(row=3, column=1, sticky=(tk.N, tk.W, tk.E, tk.S), padx=5)

        # 创建一个垂直布局
        plot_inner = ttk.Frame(plot_frame)
        plot_inner.pack(fill=tk.BOTH, expand=True)

        self.fig = plt.Figure(figsize=(9, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_inner)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk
        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_inner)
        self.toolbar.update()

        # 状态标签
        self.status_label = ttk.Label(plot_inner, text="就绪", foreground='blue')
        self.status_label.pack(anchor=tk.W, padx=5, pady=2)

        # 结果文本输出
        result_frame = ttk.LabelFrame(main_frame, text="6. 参数输出", padding=5)
        result_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        result_frame.grid_propagate(False)          # 防止框架自动改变大小
        result_frame.config(height=180)             # 固定高度180像素

        text_frame = ttk.Frame(result_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.result_text = tk.Text(text_frame, wrap=tk.WORD, font=('TkFixedFont', 9))
        scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.result_text.yview)
        self.result_text.configure(yscrollcommand=scrollbar.set)

        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # 网格权重
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=3)
        main_frame.rowconfigure(3, weight=1)    # 第3行（Notebook+绘图区）伸缩
        main_frame.rowconfigure(5, weight=0)    # 第5行（结果输出）固定高度，但内部滚动

    def create_preset_param_widgets(self, parent):
        tree_frame = ttk.Frame(parent)
        tree_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.tree = ttk.Treeview(tree_frame, columns=('value', 'lower', 'upper', 'fix'), height=20)
        self.tree.heading('#0', text='参数')
        self.tree.heading('value', text='初始值')
        self.tree.heading('lower', text='下限')
        self.tree.heading('upper', text='上限')
        self.tree.heading('fix', text='固定')
        self.tree.column('#0', width=100)
        self.tree.column('value', width=100)
        self.tree.column('lower', width=100)
        self.tree.column('upper', width=100)
        self.tree.column('fix', width=50)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')

        self.tree.bind('<Double-1>', self.edit_preset_cell)
        self.preset_param_vars = []

    def edit_preset_cell(self, event):
        item = self.tree.selection()[0]
        col = self.tree.identify_column(event.x)
        col_index = int(col.replace('#', '')) - 1
        idx = self.tree.index(item)

        if col_index == 3:
            current = self.tree.set(item, 'fix')
            new = '' if current == '✓' else '✓'
            self.tree.set(item, 'fix', new)
            self.preset_param_vars[idx][4].set(new == '✓')
        else:
            x, y, w, h = self.tree.bbox(item, column=col)
            value = self.tree.set(item, col)
            entry = ttk.Entry(self.tree)
            entry.place(x=x, y=y, width=w, height=h)
            entry.insert(0, value)
            entry.focus()
            def save_edit(ev):
                new_val = entry.get()
                self.tree.set(item, col, new_val)
                entry.destroy()
                if col_index == 0:
                    self.preset_param_vars[idx][1].set(new_val)
                elif col_index == 1:
                    self.preset_param_vars[idx][2].set(new_val)
                elif col_index == 2:
                    self.preset_param_vars[idx][3].set(new_val)
            entry.bind('<Return>', save_edit)
            entry.bind('<FocusOut>', save_edit)

    def set_preset_model(self, model_name):
        _, self.param_names, self.param_units = MODELS[model_name]
        self.preset_param_vars = []
        for row in self.tree.get_children():
            self.tree.delete(row)

        for i, name in enumerate(self.param_names):
            if 'R' in name:
                init, low, high = 10.0, 0.0, 1e15
            elif 'C' in name:
                init, low, high = 1e-6, 1e-20, 0.1
            elif 'n' in name:
                init, low, high = 0.8, 0.5, 1.0
            elif 'sigma' in name:
                init, low, high = 1e-6, 0, 1e-3
            else:
                init, low, high = 0.0, -1e6, 1e6

            init_var = tk.StringVar(value=str(init))
            lower_var = tk.StringVar(value=str(low))
            upper_var = tk.StringVar(value=str(high))
            fix_var = tk.BooleanVar(value=False)
            self.preset_param_vars.append((name, init_var, lower_var, upper_var, fix_var))
            self.tree.insert('', 'end', text=name,
                             values=(init_var.get(), lower_var.get(), upper_var.get(), ''))

    def on_model_change(self, event=None):
        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            current = self.left_notebook.select()
            if current == str(self.preset_frame):
                self.left_notebook.select(self.graph_frame)
                self.current_editor = self.graph_editor
            else:
                self.update_current_editor_from_tab()
            if self.current_editor and hasattr(self.current_editor, 'update_param_table'):
                self.current_editor.update_param_table()
        else:
            self.left_notebook.select(self.preset_frame)
            self.set_preset_model(model_name)

    def update_current_editor_from_tab(self):
        tab = self.left_notebook.select()
        if tab == str(self.graph_frame):
            self.current_editor = self.graph_editor
        elif tab == str(self.text_frame):
            self.current_editor = self.text_editor
        else:
            self.current_editor = None

    def on_tab_changed(self, event):
        self.update_current_editor_from_tab()
        if self.model_combo.get() == "自定义模型" and self.current_editor:
            if hasattr(self.current_editor, 'update_param_table'):
                self.current_editor.update_param_table()

    def on_graph_update(self):
        pass

    def on_text_update(self):
        pass

    def on_graph_circuit_built(self, node):
        self.text_editor.set_circuit_node(node)
        self.left_notebook.select(self.text_frame)
        messagebox.showinfo("同步完成", "电路已同步到文本编辑器")

    def run_fit(self):
        if self.freq is None or self.Z_exp is None:
            messagebox.showwarning("警告", "请先加载阻抗数据文件！")
            return

        try:
            maxfev = int(self.maxfev_var.get())
        except ValueError:
            messagebox.showerror("错误", "迭代次数必须为整数！")
            return
        method = self.method_var.get()
        weight_method = self.weight_method_var.get()

        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            if self.current_editor is None:
                messagebox.showerror("错误", "请切换到图形或文本电路编辑器标签页")
                return
            editor = self.current_editor
            if not hasattr(editor, 'param_vars'):
                messagebox.showerror("错误", "编辑器无参数表格")
                return
            param_vars = editor.param_vars
            self.param_names = [pv[0] for pv in param_vars]
            self.param_units = [pv[5] if len(pv)>5 else '' for pv in param_vars]
            p0_all = []
            lower_all = []
            upper_all = []
            fixed_mask = []
            fixed_values = []
            for pv in param_vars:
                try:
                    val = float(pv[1].get())
                    low = float(pv[2].get())
                    high = float(pv[3].get())
                    fix = pv[4].get()
                except ValueError:
                    messagebox.showerror("错误", f"参数 {pv[0]} 数值格式错误")
                    return
                p0_all.append(val)
                lower_all.append(low)
                upper_all.append(high)
                fixed_mask.append(fix)
                fixed_values.append(val if fix else None)

            circuit_node = editor.get_circuit_node()
            if circuit_node is None or (not circuit_node.elements and not circuit_node.subcircuits):
                messagebox.showerror("错误", "电路为空，请先构建电路")
                return

            def custom_model_func(f, *params):
                param_dict = {name: params[i] for i, name in enumerate(self.param_names)}
                return circuit_node.impedance(f, param_dict)

            self.current_model_func = custom_model_func
        else:
            self.current_model_func, self.param_names, self.param_units = MODELS[model_name]
            p0_all = []
            lower_all = []
            upper_all = []
            fixed_mask = []
            fixed_values = []
            for i, (name, init_var, lower_var, upper_var, fix_var) in enumerate(self.preset_param_vars):
                try:
                    val = float(init_var.get())
                    low = float(lower_var.get())
                    up = float(upper_var.get())
                    fix = fix_var.get()
                except ValueError:
                    messagebox.showerror("错误", f"参数 {name} 数值格式错误")
                    return
                p0_all.append(val)
                lower_all.append(low)
                upper_all.append(up)
                fixed_mask.append(fix)
                fixed_values.append(val if fix else None)

        free_indices = [i for i, fix in enumerate(fixed_mask) if not fix]
        if not free_indices:
            messagebox.showerror("错误", "没有可拟合的自由参数！")
            return

        p0_free = [p0_all[i] for i in free_indices]
        lower_free = [lower_all[i] for i in free_indices]
        upper_free = [upper_all[i] for i in free_indices]

        if method == 'lm':
            if any(l > -1e12 for l in lower_free) or any(u < 1e12 for u in upper_free):
                messagebox.showinfo("LM 方法提示", "Levenberg-Marquardt 方法不支持参数边界，将忽略边界。")
            use_bounds = False
        else:
            use_bounds = True

        Z_mag_exp = np.abs(self.Z_exp)

        def residuals(free_params):
            all_params = []
            free_idx = 0
            for i in range(len(self.param_names)):
                if fixed_mask[i]:
                    all_params.append(fixed_values[i])
                else:
                    all_params.append(free_params[free_idx])
                    free_idx += 1
            Z_calc = self.current_model_func(self.freq, *all_params)

            if weight_method.startswith('Data-'):
                base = Z_mag_exp
            else:
                base = np.abs(Z_calc)

            if 'Unit' in weight_method:
                w = np.ones_like(base)
            elif 'Proportional' in weight_method:
                w = 1.0 / (base + 1e-12)
            elif 'Modulus' in weight_method:
                w = 1.0 / (base**2 + 1e-12)
            elif 'Special' in weight_method:
                w = np.ones_like(base)
                if not self._special_warning:
                    messagebox.showinfo("提示", "Special权重暂按Unit处理。")
                    self._special_warning = True
            else:
                w = np.ones_like(base)

            sqrt_w = np.sqrt(w)
            resid_real = (self.Z_exp.real - Z_calc.real) * sqrt_w
            resid_imag = (self.Z_exp.imag - Z_calc.imag) * sqrt_w
            return np.concatenate((resid_real, resid_imag))

        try:
            if use_bounds:
                result = least_squares(residuals, p0_free, bounds=(lower_free, upper_free),
                                       method=method, max_nfev=maxfev)
            else:
                result = least_squares(residuals, p0_free, method='lm', max_nfev=maxfev)

            if not result.success:
                messagebox.showwarning("拟合警告", f"优化器未完全收敛: {result.message}")

            opt_free = result.x
            opt_all = []
            free_idx = 0
            for i in range(len(self.param_names)):
                if fixed_mask[i]:
                    opt_all.append(fixed_values[i])
                else:
                    opt_all.append(opt_free[free_idx])
                    free_idx += 1
            opt_all = np.array(opt_all)

            pcov_full = np.zeros((len(self.param_names), len(self.param_names)))
            if result.jac is not None and result.cost is not None:
                cost = 2 * result.cost
                dof = len(self.freq) * 2 - len(free_indices)
                if dof > 0 and result.jac.shape[0] >= result.jac.shape[1]:
                    try:
                        J = result.jac
                        JTJ_inv = np.linalg.inv(J.T @ J)
                        pcov_free = JTJ_inv * (cost / dof)
                        for i, fi in enumerate(free_indices):
                            for j, fj in enumerate(free_indices):
                                pcov_full[fi, fj] = pcov_free[i, j]
                    except:
                        pass

            self.fit_result = opt_all
            self.pcov = pcov_full

            Z_fit = self.current_model_func(self.freq, *opt_all)
            metrics = self.calculate_fit_metrics(self.Z_exp, Z_fit, self.freq)
            self.Z_fit = Z_fit   # 新增：保存拟合曲线数据
            self.display_results(opt_all, pcov_full, metrics)
            self.plot_results(Z_fit)
            messagebox.showinfo("提示", "拟合完成")

        except Exception as e:
            messagebox.showerror("拟合失败", f"错误信息:\n{str(e)}")

    def apply_result_to_initial(self):
        if self.fit_result is None:
            messagebox.showinfo("提示", "暂无拟合结果，请先运行拟合。")
            return
        if len(self.fit_result) != len(self.param_names):
            messagebox.showerror("错误", "拟合结果参数数量与当前模型不匹配。")
            return

        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            if self.current_editor is None:
                messagebox.showerror("错误", "请切换到图形或文本电路编辑器标签页")
                return
            editor = self.current_editor
            if not hasattr(editor, 'param_vars'):
                messagebox.showerror("错误", "编辑器无参数表格")
                return
            for i, val in enumerate(self.fit_result):
                editor.param_vars[i][1].set(f"{val:.4e}")
                item_id = editor.param_tree.get_children()[i]
                editor.param_tree.set(item_id, column='value', value=f"{val:.4e}")
            messagebox.showinfo("完成", "已将拟合结果更新到电路参数初始值。")
        else:
            for i, val in enumerate(self.fit_result):
                self.preset_param_vars[i][1].set(f"{val:.4e}")
                item_id = self.tree.get_children()[i]
                self.tree.set(item_id, column='value', value=f"{val:.4e}")
            messagebox.showinfo("完成", "已将拟合结果更新到初始值。")

    def export_results(self):
        if not hasattr(self, 'Z_fit') or self.Z_fit is None:
            messagebox.showwarning("警告", "没有可导出的拟合曲线，请先运行拟合。")
            return
        filepath = filedialog.asksaveasfilename(
            title="保存拟合曲线数据",
            defaultextension=".txt",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        if not filepath:
            return
        try:
            # 准备数据：频率，实部，虚部
            data = np.column_stack((self.freq, self.Z_fit.real, self.Z_fit.imag))
            header = "频率(Hz)\t实部(Ω)\t虚部(Ω)"
            np.savetxt(filepath, data, delimiter='\t', header=header, comments='')
            messagebox.showinfo("成功", f"拟合曲线数据已保存到:\n{filepath}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败:\n{str(e)}")
            
    def calculate_fit_metrics(self, Z_exp, Z_fit, freq):
        """计算拟合优度指标"""
        resid_real = Z_exp.real - Z_fit.real
        resid_imag = Z_exp.imag - Z_fit.imag
        wssr = np.sum(resid_real**2 + resid_imag**2)
        n = len(freq) * 2
        rmse = np.sqrt(wssr / n)
        Z_mag = np.abs(Z_exp)
        relative_error = np.sqrt(np.mean((resid_real**2 + resid_imag**2) / (Z_mag**2 + 1e-12)))
        return {
            'WSSR': wssr,
            'RMSE': rmse,
            'Relative RMSE': relative_error,
            'Data points': n // 2
        }

    def display_results(self, popt, pcov, metrics=None):   # ← 确保有第三个参数
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "===== 拟合结果 =====\n")
        for i, name in enumerate(self.param_names):
            perr = np.sqrt(pcov[i, i]) if pcov[i, i] > 0 else 0
            unit = self.param_units[i] if i < len(self.param_units) else ''
            line = f"{name:8s} = {popt[i]:.4e} ± {perr:.4e} {unit}\n"
            self.result_text.insert(tk.END, line)
        if metrics is not None:
            self.result_text.insert(tk.END, "\n===== 拟合优度 =====\n")
            self.result_text.insert(tk.END, f"加权残差平方和 (WSSR): {metrics['WSSR']:.4e}\n")
            self.result_text.insert(tk.END, f"均方根误差 (RMSE): {metrics['RMSE']:.4e} Ω\n")
            self.result_text.insert(tk.END, f"相对均方根误差: {metrics['Relative RMSE']:.6%}\n")
            self.result_text.insert(tk.END, f"数据点数量: {metrics['Data points']}\n")

    def plot_results(self, Z_fit=None, curve_label="Fitted"):
        self.fig.clear()

        # 创建两个子图
        ax1 = self.fig.add_subplot(2, 1, 1)
        ax2 = self.fig.add_subplot(2, 1, 2)

        # ---------- 情况1：只绘制实验数据（无拟合曲线）----------
        if Z_fit is None:
            # 创建相位轴（只创建一次）
            ax2_twin = ax2.twinx()
            color_idx = 0
            for name, (freq, Z) in self.data_sets.items():
                color = self.data_colors[color_idx % len(self.data_colors)]
                # 当前数据高亮：更大标记、更粗线、不透明
                if name == self.current_data_name:
                    marker_size = 8
                    linewidth = 2
                    alpha = 1.0
                    label_prefix = "[Current] "
                else:
                    marker_size = 4
                    linewidth = 1
                    alpha = 0.6
                    label_prefix = ""

                # Nyquist 图
                ax1.plot(Z.real, -Z.imag, 'o', markerfacecolor='white',
                         markeredgecolor=color, markersize=marker_size, alpha=alpha,
                         label=f'{label_prefix}{name}')
                # Bode 模值
                ax2.loglog(freq, np.abs(Z), 'o', markerfacecolor='white',
                           markeredgecolor=color, markersize=marker_size, alpha=alpha)
                # Bode 相位
                phase = np.angle(Z, deg=True)
                ax2_twin.semilogx(freq, phase, 's', markerfacecolor='white',
                                  markeredgecolor=color, markersize=marker_size, alpha=alpha)
                color_idx += 1

            # 设置 Nyquist 图样式
            ax1.set_xlabel("Z' (Ω)")
            ax1.set_ylabel("-Z'' (Ω)")
            ax1.set_title("Nyquist Figure")
            ax1.legend()
            ax1.grid(True, linestyle='--', alpha=0.6)
            ax1.axis('equal')

            # 设置 Bode 图样式
            ax2.set_xlabel('Frequency (Hz)')
            ax2.set_ylabel('|Z| (Ω)', color='tab:blue')
            ax2.tick_params(axis='y', labelcolor='tab:blue')
            ax2.grid(True, linestyle='--', alpha=0.6, which='both')

            ax2_twin.set_ylabel('Phase (°)', color='tab:red')
            ax2_twin.tick_params(axis='y', labelcolor='tab:red')
            ax2_twin.grid(True, linestyle='--', alpha=0.6)
            ax2_twin.invert_yaxis()   # 0度在底部

        # ---------- 情况2：绘制拟合曲线（仅显示当前数据 + 拟合曲线）----------
        else:
            # Nyquist 图
            ax1.plot(self.Z_exp.real, -self.Z_exp.imag, 'o', markerfacecolor='white',
                     markeredgecolor='royalblue', markersize=4, label='data')
            ax1.plot(Z_fit.real, -Z_fit.imag, '-', color='crimson', linewidth=1.5, label=curve_label)
            ax1.set_xlabel("Z' (Ω)")
            ax1.set_ylabel("-Z'' (Ω)")
            ax1.set_title("Nyquist Plot")
            ax1.legend()
            ax1.grid(True, linestyle='--', alpha=0.6)
            ax1.axis('equal')

            # Bode 图（双轴）
            ax2.set_xlabel('Frequency (Hz)')
            ax2.set_ylabel('|Z| (Ω)', color='tab:blue')
            ax2.loglog(self.freq, np.abs(self.Z_exp), 'o', markerfacecolor='white',
                       markeredgecolor='tab:blue', markersize=4, label='|Z| data')
            ax2.loglog(self.freq, np.abs(Z_fit), '-', color='tab:blue', linewidth=1.5, label='|Z| Fitted')
            ax2.tick_params(axis='y', labelcolor='tab:blue')
            ax2.grid(True, linestyle='--', alpha=0.6, which='both')

            ax2_twin = ax2.twinx()
            ax2_twin.set_ylabel('Phase (°)', color='tab:red')
            phase_exp = np.angle(self.Z_exp, deg=True)
            ax2_twin.semilogx(self.freq, phase_exp, 's', markerfacecolor='white',
                              markeredgecolor='tab:red', markersize=4, label='Phase data')
            phase_fit = np.angle(Z_fit, deg=True)
            ax2_twin.semilogx(self.freq, phase_fit, '-', color='tab:red', linewidth=1.5, label='Phase Fitted')
            ax2_twin.tick_params(axis='y', labelcolor='tab:red')
            ax2_twin.grid(True, linestyle='--', alpha=0.6)
            ax2_twin.invert_yaxis()

            # 合并图例（两个y轴）
            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc='best')

        self.fig.tight_layout()
        self.canvas.draw()
        
    def save_template(self):
        if self.model_combo.get() != "自定义模型":
            messagebox.showwarning("警告", "只能在自定义模型下保存模板")
            return
        if self.current_editor is None:
            messagebox.showerror("错误", "请切换到图形或文本电路编辑器")
            return
        data = self.current_editor.save_to_dict()
        filepath = filedialog.asksaveasfilename(
            title="保存电路模板",
            defaultextension=".json",
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        if not filepath:
            return
        try:
            import json
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            messagebox.showinfo("成功", f"模板已保存到:\n{filepath}")
        except Exception as e:
            messagebox.showerror("错误", f"保存失败:\n{str(e)}")

    def load_template(self):
        if self.model_combo.get() != "自定义模型":
            messagebox.showwarning("警告", "只能在自定义模型下加载模板")
            return
        if self.current_editor is None:
            messagebox.showerror("错误", "请切换到图形或文本电路编辑器")
            return
        filepath = filedialog.askopenfilename(
            title="加载电路模板",
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        if not filepath:
            return
        try:
            import json
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # 根据当前编辑器类型加载
            if self.current_editor is self.graph_editor:
                self.graph_editor.load_from_dict(data)
                # 同步到文本编辑器
                node = self.graph_editor.get_circuit_node()
                self.text_editor.set_circuit_node(node)
            elif self.current_editor is self.text_editor:
                self.text_editor.load_from_dict(data)
                # 同步到图形编辑器（简化：重建元件，但位置随机，需要手动连线）
                node = self.text_editor.get_circuit_node()
                # 清除图形编辑器，根据节点重建元件（位置简单排列）
                self.graph_editor.clear_all()
                self._build_graphics_from_node(node, start_x=200, start_y=150)
                messagebox.showinfo("提示", "图形编辑器已重建元件，请重新连接连线。")
            messagebox.showinfo("成功", "模板加载完成")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败:\n{str(e)}")

    def _build_graphics_from_node(self, node, start_x=200, start_y=150):
        """从电路节点生成图形元件（用于文本编辑器加载后同步到图形编辑器）"""
        x = start_x
        y = start_y
        def build(node, x, y):
            for elem in node.elements:
                canvas_elem = CanvasElement(self.graph_editor.canvas, self.graph_editor, elem, x, y)
                self.graph_editor.elements[elem.name] = canvas_elem
                x += 80
            for sub in node.subcircuits:
                build(sub, x, y+50)
        build(node, start_x, start_y)
        self.graph_editor.update_param_table()
        
    def start_region_select(self):
        if self.freq is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        self.toolbar.pack_forget()
        self.region_selecting = True
        self.region_ax = self.fig.axes[1]  # Bode图
        # 记录当前Bode图x轴范围，以便在拖动时保持
        self._bode_xlim = self.fig.axes[1].get_xlim()
        self.region_cid_press = self.canvas.mpl_connect('button_press_event', self.on_region_press)
        self.region_cid_release = self.canvas.mpl_connect('button_release_event', self.on_region_release)
        self.region_cid_motion = self.canvas.mpl_connect('motion_notify_event', self.on_region_motion)
        self.status_label.config(text="区域选择模式：在Bode图上拖动选择频率范围")
        
    def on_region_press(self, event):
        print("on_region_press called")
        # 允许在Bode图的任何轴上点击（主轴或相位轴），但只记录x坐标
        if not self.region_selecting or event.inaxes not in [self.fig.axes[1], self.fig.axes[2]]:
            return
        self.region_start = event.xdata
        print("start x =", self.region_start)

    def on_region_motion(self, event):
        if not self.region_selecting or self.region_start is None:
            return
        if event.xdata is None:
            return
        # 移除旧的矩形
        if self.region_rect:
            self.region_rect.remove()
        x0 = self.region_start
        x1 = event.xdata
        if x0 > x1:
            x0, x1 = x1, x0
        # 在Bode主轴上绘制矩形
        self.region_rect = self.fig.axes[1].axvspan(x0, x1, alpha=0.3, color='yellow')
        # 实时更新高亮
        self._update_highlight(x0, x1)
        # 强制保持当前轴范围，避免自动缩放
        self.fig.axes[1].set_xlim(self._bode_xlim)
        self.canvas.draw_idle()

    def on_region_release(self, event):
        if not self.region_selecting or self.region_start is None:
            return
        if event.xdata is None:
            return
        x1 = event.xdata
        x0 = self.region_start
        if x0 > x1:
            x0, x1 = x1, x0
        # 移除矩形
        if self.region_rect:
            self.region_rect.remove()
            self.region_rect = None
        # 最终更新高亮
        self._update_highlight(x0, x1)
        # 断开事件
        self.canvas.mpl_disconnect(self.region_cid_press)
        self.canvas.mpl_disconnect(self.region_cid_release)
        self.canvas.mpl_disconnect(self.region_cid_motion)
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_label.config(text="就绪")
        # 弹出预设电路选择对话框，传递频率范围
        self.show_preset_circuit_dialog(x0, x1)
        
    def quick_fit_on_region(self, fmin, fmax):
        """在选定的频率范围内进行快速拟合"""
        indices = np.where((self.freq >= fmin) & (self.freq <= fmax))[0]
        if len(indices) < 3:
            messagebox.showerror("错误", "选择的区域数据点太少，无法拟合")
            return
        freq_region = self.freq[indices]
        Z_region = self.Z_exp[indices]

        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            if self.current_editor is None:
                messagebox.showerror("错误", "请切换到图形或文本电路编辑器")
                return
            editor = self.current_editor
            if not hasattr(editor, 'param_vars'):
                return
            param_vars = editor.param_vars
            param_names = [pv[0] for pv in param_vars]
            p0_all = []
            lower_all = []
            upper_all = []
            fixed_mask = []
            fixed_values = []
            for pv in param_vars:
                try:
                    val = float(pv[1].get())
                    low = float(pv[2].get())
                    high = float(pv[3].get())
                    fix = pv[4].get()
                except ValueError:
                    messagebox.showerror("错误", f"参数 {pv[0]} 数值格式错误")
                    return
                p0_all.append(val)
                lower_all.append(low)
                upper_all.append(high)
                fixed_mask.append(fix)
                fixed_values.append(val if fix else None)

            circuit_node = editor.get_circuit_node()
            if circuit_node is None or (not circuit_node.elements and not circuit_node.subcircuits):
                messagebox.showerror("错误", "电路为空")
                return
            def model_func(f, *params):
                param_dict = {name: params[i] for i, name in enumerate(param_names)}
                return circuit_node.impedance(f, param_dict)
        else:
            model_func, param_names, param_units = MODELS[model_name]
            p0_all = []
            lower_all = []
            upper_all = []
            fixed_mask = []
            fixed_values = []
            for i, (name, init_var, lower_var, upper_var, fix_var) in enumerate(self.preset_param_vars):
                try:
                    val = float(init_var.get())
                    low = float(lower_var.get())
                    up = float(upper_var.get())
                    fix = fix_var.get()
                except ValueError:
                    messagebox.showerror("错误", f"参数 {name} 数值格式错误")
                    return
                p0_all.append(val)
                lower_all.append(low)
                upper_all.append(up)
                fixed_mask.append(fix)
                fixed_values.append(val if fix else None)

        free_indices = [i for i, fix in enumerate(fixed_mask) if not fix]
        if not free_indices:
            messagebox.showerror("错误", "没有可拟合的自由参数")
            return

        p0_free = [p0_all[i] for i in free_indices]
        lower_free = [lower_all[i] for i in free_indices]
        upper_free = [upper_all[i] for i in free_indices]

        weight_method = self.weight_method_var.get()
        Z_mag_region = np.abs(Z_region)

        def residuals(free_params):
            all_params = []
            free_idx = 0
            for i in range(len(param_names)):
                if fixed_mask[i]:
                    all_params.append(fixed_values[i])
                else:
                    all_params.append(free_params[free_idx])
                    free_idx += 1
            Z_calc = model_func(freq_region, *all_params)

            if weight_method.startswith('Data-'):
                base = Z_mag_region
            else:
                base = np.abs(Z_calc)

            if 'Unit' in weight_method:
                w = np.ones_like(base)
            elif 'Proportional' in weight_method:
                w = 1.0 / (base + 1e-12)
            elif 'Modulus' in weight_method:
                w = 1.0 / (base**2 + 1e-12)   # 修正行
            elif 'Special' in weight_method:
                w = np.ones_like(base)
            else:
                w = np.ones_like(base)

            sqrt_w = np.sqrt(w)
            resid_real = (Z_region.real - Z_calc.real) * sqrt_w
            resid_imag = (Z_region.imag - Z_calc.imag) * sqrt_w
            return np.concatenate((resid_real, resid_imag))

        try:
            result = least_squares(residuals, p0_free, bounds=(lower_free, upper_free),
                                   method='trf', max_nfev=200)
            if not result.success:
                messagebox.showwarning("预拟合警告", "预拟合未完全收敛，但结果可能可用")
            opt_free = result.x
            opt_all = []
            free_idx = 0
            for i in range(len(param_names)):
                if fixed_mask[i]:
                    opt_all.append(fixed_values[i])
                else:
                    opt_all.append(opt_free[free_idx])
                    free_idx += 1
            # 更新参数表格的初始值
            if model_name == "自定义模型":
                for i, val in enumerate(opt_all):
                    editor.param_vars[i][1].set(f"{val:.4e}")
                    item_id = editor.param_tree.get_children()[i]
                    editor.param_tree.set(item_id, column='value', value=f"{val:.4e}")
            else:
                for i, val in enumerate(opt_all):
                    self.preset_param_vars[i][1].set(f"{val:.4e}")
                    item_id = self.tree.get_children()[i]
                    self.tree.set(item_id, column='value', value=f"{val:.4e}")
            messagebox.showinfo("预拟合完成", "参数已更新到初始值")
        except Exception as e:
            messagebox.showerror("预拟合失败", str(e))

    def show_preset_circuit_dialog(self, fmin, fmax):
        """显示预设电路选择对话框，频率区间 [fmin, fmax]"""
        # 找到频率范围内的点
        indices = np.where((self.freq >= fmin) & (self.freq <= fmax))[0]
        if len(indices) < 3:
            messagebox.showerror("错误", "选择的频率区间内数据点太少，无法拟合")
            return
        self._region_indices = indices  # 保存供 quick_fit_preset 使用

        dialog = tk.Toplevel(self.root)
        dialog.title("选择预设电路")
        dialog.geometry("300x400")
        dialog.transient(self.root)
        dialog.grab_set()

        ttk.Label(dialog, text="选择电路类型:").pack(pady=10)

        circuits = [
            ("Rs-C", "Rs-C"),
            ("Rs-CPE", "Rs-CPE"),
            ("Rs-(C//Rp)", "Rs-(C//Rp)"),
            ("Rs-(CPE//Rp)", "Rs-(CPE//Rp)"),
            ("Rs-Ws", "Rs-Ws"),
            ("Rs-Wo", "Rs-Wo")
        ]
        self.circuit_var = tk.StringVar(value=circuits[0][0])
        for text, value in circuits:
            ttk.Radiobutton(dialog, text=text, variable=self.circuit_var, value=value).pack(anchor=tk.W, padx=20)

        def do_fit():
            circuit = self.circuit_var.get()
            dialog.destroy()
            self.quick_fit_preset(circuit, self._region_indices)

        ttk.Button(dialog, text="拟合", command=do_fit).pack(pady=20)
        
    def quick_fit_preset(self, circuit_type, indices):
        """对所选数据点用预设电路进行拟合，并将结果更新到当前模型的初始值"""
        freq_region = self.freq[indices]
        Z_region = self.Z_exp[indices]

        # 定义预设电路的阻抗函数
        def model_Rs_C(f, Rs, C):
            return Rs + 1/(1j*2*np.pi*f*C)

        def model_Rs_CPE(f, Rs, Q, n):
            return Rs + 1/(Q * (1j*2*np.pi*f)**n)

        def model_Rs_C_Rp(f, Rs, C, Rp):
            Zc = 1/(1j*2*np.pi*f*C)
            return Rs + 1/(1/Rp + 1/Zc)

        def model_Rs_CPE_Rp(f, Rs, Q, n, Rp):
            Zcpe = 1/(Q * (1j*2*np.pi*f)**n)
            return Rs + 1/(1/Rp + 1/Zcpe)

        def model_Rs_Ws(f, Rs, sigma):
            # 半无限Warburg
            return Rs + sigma*(1-1j)/np.sqrt(2*np.pi*f + 1e-12)

        def model_Rs_Wo(f, Rs, Y0, B):
            # 有限Warburg (open)
            s = 1j*2*np.pi*f
            sqrt_s = np.sqrt(s + 1e-12)
            Zw = np.tanh(B * sqrt_s) / (Y0 * sqrt_s)
            return Rs + Zw

        # 根据电路类型选择模型和初始参数
        if circuit_type == "Rs-C":
            model = model_Rs_C
            param_names = ['Rs', 'C']
            p0 = [10.0, 1e-6]
            bounds = ([-np.inf, 0], [np.inf, np.inf])
        elif circuit_type == "Rs-CPE":
            model = model_Rs_CPE
            param_names = ['Rs', 'Q', 'n']
            p0 = [10.0, 1e-6, 0.8]
            bounds = ([-np.inf, 0, 0.5], [np.inf, np.inf, 1.0])
        elif circuit_type == "Rs-(C//Rp)":
            model = model_Rs_C_Rp
            param_names = ['Rs', 'C', 'Rp']
            p0 = [10.0, 1e-6, 100.0]
            bounds = ([-np.inf, 0, 0], [np.inf, np.inf, np.inf])
        elif circuit_type == "Rs-(CPE//Rp)":
            model = model_Rs_CPE_Rp
            param_names = ['Rs', 'Q', 'n', 'Rp']
            p0 = [10.0, 1e-6, 0.8, 100.0]
            bounds = ([-np.inf, 0, 0.5, 0], [np.inf, np.inf, 1.0, np.inf])
        elif circuit_type == "Rs-Ws":
            model = model_Rs_Ws
            param_names = ['Rs', 'sigma']
            p0 = [10.0, 1e-6]
            bounds = ([-np.inf, 0], [np.inf, np.inf])
        elif circuit_type == "Rs-Wo":
            model = model_Rs_Wo
            param_names = ['Rs', 'Y0', 'B']
            p0 = [10.0, 1e-6, 1e-6]
            bounds = ([-np.inf, 0, 0], [np.inf, np.inf, np.inf])
        else:
            return

        # 残差函数
        def residuals(params):
            Z_calc = model(freq_region, *params)
            resid_real = Z_region.real - Z_calc.real
            resid_imag = Z_region.imag - Z_calc.imag
            return np.concatenate((resid_real, resid_imag))

        try:
            result = least_squares(residuals, p0, bounds=bounds, method='trf', max_nfev=500)
            if not result.success:
                messagebox.showwarning("预拟合警告", "预拟合未完全收敛，但结果可能可用")
            opt_params = result.x
            # 将结果更新到当前模型的初始值
            # 弹出参数映射对话框
            self._show_parameter_mapping_dialog(param_names, opt_params)
            messagebox.showinfo("预拟合完成", "参数已更新到当前模型的初始值")
        except Exception as e:
            messagebox.showerror("预拟合失败", str(e))
            # 清除高亮
        self.highlight_region_on_nyquist(None)
            
    def get_current_model_param_info(self):
        """获取当前模型的参数名列表和初始值列表"""
        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            if self.current_editor is None:
                return [], []
            # 从编辑器的 param_vars 获取
            param_names = [pv[0] for pv in self.current_editor.param_vars]
            init_values = [float(pv[1].get()) for pv in self.current_editor.param_vars]
            return param_names, init_values
        else:
            # 预定义模型
            param_names = self.param_names  # 注意：self.param_names 可能在 set_preset_model 时设置
            init_values = [float(var[1].get()) for var in self.preset_param_vars]
            return param_names, init_values
        
    def _show_parameter_mapping_dialog(self, preset_names, preset_values):
        """显示参数映射对话框，让用户将预设值映射到当前模型的参数"""
        current_names, current_vals = self.get_current_model_param_info()
        if not current_names:
            messagebox.showerror("错误", "无法获取当前模型参数")
            return

        dialog = tk.Toplevel(self.root)
        dialog.title("参数映射")
        dialog.geometry("500x300")
        dialog.transient(self.root)
        dialog.grab_set()

        # 创建表格
        frame = ttk.Frame(dialog)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 表头
        ttk.Label(frame, text="预设参数", font=('Arial', 10, 'bold')).grid(row=0, column=0, padx=5, pady=5)
        ttk.Label(frame, text="预设值", font=('Arial', 10, 'bold')).grid(row=0, column=1, padx=5, pady=5)
        ttk.Label(frame, text="映射到当前参数", font=('Arial', 10, 'bold')).grid(row=0, column=2, padx=5, pady=5)
        ttk.Label(frame, text="当前初始值", font=('Arial', 10, 'bold')).grid(row=0, column=3, padx=5, pady=5)

        # 存储 Combobox 变量
        combo_vars = []
        for i, (pname, pval) in enumerate(zip(preset_names, preset_values)):
            row = i+1
            ttk.Label(frame, text=pname).grid(row=row, column=0, padx=5, pady=2)
            ttk.Label(frame, text=f"{pval:.4e}").grid(row=row, column=1, padx=5, pady=2)

            var = tk.StringVar()
            combo = ttk.Combobox(frame, textvariable=var, values=[''] + current_names, state='readonly')
            combo.grid(row=row, column=2, padx=5, pady=2)
            # 尝试自动匹配
            default_match = ''
            for cn in current_names:
                if pname.lower() in cn.lower() or cn.lower() in pname.lower():
                    default_match = cn
                    break
            var.set(default_match)
            combo_vars.append((var, pval))

            # 显示当前初始值（如果有匹配则高亮）
            current_val_display = ''
            if default_match:
                idx = current_names.index(default_match)
                current_val_display = f"{current_vals[idx]:.4e}"
            ttk.Label(frame, text=current_val_display).grid(row=row, column=3, padx=5, pady=2)

        def apply():
            # 更新参数
            for var, pval in combo_vars:
                target = var.get()
                if not target:
                    continue
                # 找到目标参数在 current_names 中的索引
                if target in current_names:
                    idx = current_names.index(target)
                    # 更新对应的参数初始值
                    if self.model_combo.get() == "自定义模型":
                        self.current_editor.param_vars[idx][1].set(f"{pval:.4e}")
                        item_id = self.current_editor.param_tree.get_children()[idx]
                        self.current_editor.param_tree.set(item_id, column='value', value=f"{pval:.4e}")
                    else:
                        self.preset_param_vars[idx][1].set(f"{pval:.4e}")
                        item_id = self.tree.get_children()[idx]
                        self.tree.set(item_id, column='value', value=f"{pval:.4e}")
            dialog.destroy()
            messagebox.showinfo("完成", "参数已更新")

        ttk.Button(dialog, text="应用", command=apply).pack(pady=10)
        
    def highlight_region_on_nyquist(self, indices):
        """在Nyquist图上高亮选中的数据点"""
        self.highlight_indices = indices
        ax = self.fig.axes[0]
        ax.clear()
        # 绘制所有点（灰色）
        ax.plot(self.Z_exp.real, -self.Z_exp.imag, 'o', color='lightgray', markersize=3, label='所有数据')
        if indices is not None and len(indices) > 0:
            Z_sel = self.Z_exp[indices]
            ax.plot(Z_sel.real, -Z_sel.imag, 'o', color='red', markersize=5, label='选中区域')
        ax.set_xlabel("Z' (Ω)")
        ax.set_ylabel("-Z'' (Ω)")
        ax.set_title("Nyquist 图")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.axis('equal')
        self.canvas.draw_idle()
    
    def _update_highlight(self, fmin, fmax):
        """根据频率范围高亮Nyquist图上对应的数据点"""
        indices = np.where((self.freq >= fmin) & (self.freq <= fmax))[0]
        # 移除旧的高亮点
        if self._highlight_points is not None:
            self._highlight_points.remove()
            self._highlight_points = None
        if len(indices) > 0:
            x = self.Z_exp.real[indices]
            y = -self.Z_exp.imag[indices]
            ax = self.fig.axes[0]
            self._highlight_points = ax.scatter(x, y, color='red', s=30, zorder=5, label='选中区域')
            # 确保图例不重复
            handles, labels = ax.get_legend_handles_labels()
            if '选中区域' not in labels:
                ax.legend()
        self.canvas.draw_idle()
        
    def load_multiple_files(self):
        files = filedialog.askopenfilenames(
            title="选择多个阻抗数据文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        if not files:
            return
        for filepath in files:
            try:
                freq, real, imag = load_impedance_data(filepath)
                Z_exp = real + 1j * imag
                name = filepath.split('/')[-1]
                base_name = name
                count = 1
                while name in self.data_sets:
                    name = f"{base_name}_{count}"
                    count += 1
                self.data_sets[name] = (freq, Z_exp)
            except Exception as e:
                messagebox.showerror("错误", f"文件 {filepath} 读取失败:\n{str(e)}")
        # 更新下拉框
        self.data_selector['values'] = list(self.data_sets.keys())
        if self.data_sets:
            # 默认选择第一个
            first = list(self.data_sets.keys())[0]
            self.data_selector.set(first)
            self._set_current_data(first)
        else:
            self._clear_display()
            
    def _set_current_data(self, name):
        if name in self.data_sets:
            self.freq, self.Z_exp = self.data_sets[name]
            self.current_data_name = name
            self.file_label.config(text=f"当前数据: {name} ({len(self.freq)} 点)")
            self.plot_results()  # 只显示实验数据
            # 清除之前的拟合结果
            self.fit_result = None
            self.Z_fit = None
            self.result_text.delete(1.0, tk.END)

    def on_data_selected(self, event):
        name = self.data_selector.get()
        if name:
            self._set_current_data(name)
            
    def run_simulation(self):
        if self.freq is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        model_name = self.model_combo.get()
        if model_name == "自定义模型":
            if self.current_editor is None:
                messagebox.showerror("错误", "请切换到图形或文本电路编辑器")
                return
            editor = self.current_editor
            if not hasattr(editor, 'param_vars'):
                return
            param_vars = editor.param_vars
            param_names = [pv[0] for pv in param_vars]
            p0_all = []
            for pv in param_vars:
                try:
                    val = float(pv[1].get())
                except ValueError:
                    messagebox.showerror("错误", f"参数 {pv[0]} 数值格式错误")
                    return
                p0_all.append(val)
            circuit_node = editor.get_circuit_node()
            if circuit_node is None or (not circuit_node.elements and not circuit_node.subcircuits):
                messagebox.showerror("错误", "电路为空")
                return
            def model_func(f):
                param_dict = {name: p0_all[i] for i, name in enumerate(param_names)}
                return circuit_node.impedance(f, param_dict)
        else:
            model_func, param_names, param_units = MODELS[model_name]
            p0_all = []
            for i, (name, init_var, lower_var, upper_var, fix_var) in enumerate(self.preset_param_vars):
                try:
                    val = float(init_var.get())
                except ValueError:
                    messagebox.showerror("错误", f"参数 {name} 数值格式错误")
                    return
                p0_all.append(val)
            def model_func(f):
                return model_func(f, *p0_all)  # 注意：这里的 model_func 是外层函数，内部重新定义可能冲突，改用另一个名字

        # 为了避免命名冲突，将预定义模型的函数命名为 base_model_func
        if model_name != "自定义模型":
            base_model_func, _, _ = MODELS[model_name]
            def model_func(f):
                return base_model_func(f, *p0_all)

        # 计算理论阻抗
        Z_sim = model_func(self.freq)
        # 绘制
        self.plot_results(Z_sim, curve_label="Fitted")

    def _clear_display(self):
        self.freq = None
        self.Z_exp = None
        self.current_data_name = None
        self.fit_result = None
        self.Z_fit = None
        self.fig.clear()
        self.canvas.draw()
        
    def remove_current_data(self):
        """从数据池中移除当前选中的数据"""
        if not self.current_data_name:
            messagebox.showwarning("警告", "没有选中的数据")
            return
        del self.data_sets[self.current_data_name]
        # 更新下拉框
        self.data_selector['values'] = list(self.data_sets.keys())
        if self.data_sets:
            # 默认选中第一个
            first = list(self.data_sets.keys())[0]
            self.data_selector.set(first)
            self._set_current_data(first)
        else:
            self._clear_display()
            self.data_selector.set('')
            self.file_label.config(text="未加载文件")

    def clear_all_data(self):
        """清空整个数据池"""
        if not self.data_sets:
            return
        result = messagebox.askyesno("确认", "确定要清空所有数据吗？")
        if result:
            self.data_sets.clear()
            self.data_selector['values'] = []
            self.data_selector.set('')
            self._clear_display()
            self.file_label.config(text="未加载文件")
            
    def show_residual_window(self):
        """弹出新窗口显示残差图"""
        if not hasattr(self, 'Z_fit') or self.Z_fit is None:
            messagebox.showinfo("提示", "没有可用的拟合结果，请先运行拟合")
            return

        # 创建新窗口
        win = tk.Toplevel(self.root)
        win.title("残差图")
        win.geometry("800x500")

        fig = plt.Figure(figsize=(7, 4), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        ax = fig.add_subplot(111)
        resid_real = self.Z_exp.real - self.Z_fit.real
        resid_imag = self.Z_exp.imag - self.Z_fit.imag
        ax.semilogx(self.freq, resid_real, 'o-', markersize=3, label='实部残差', color='green')
        ax.semilogx(self.freq, resid_imag, 's-', markersize=3, label='虚部残差', color='purple')
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("残差 (Ω)")
        ax.set_title("拟合残差 vs 频率")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)

        fig.tight_layout()
        canvas.draw()

# ===================== 启动程序 =====================
if __name__ == "__main__":
    root = tk.Tk()
    app = ImpedanceFitApp(root)
    root.mainloop()