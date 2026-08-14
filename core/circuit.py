"""Equivalent-circuit tree model.

A circuit is an ordered tree:

* leaves are :class:`CircuitElement` objects (R, C, L, Q, W, WF),
* internal nodes (:class:`CircuitNode`) hold an ordered list of children
  (elements or sub-circuits) plus ``len(children) - 1`` connections that
  combine them from left to right in series or parallel.

Example: ``R_s + (R_ct || CPE_g) + (R_rec || CPE_mu)`` is a root node with
children ``[R_s, node(R_ct || CPE_g), node(R_rec || CPE_mu)]`` and two
series connections.

This fixes a fragility of the legacy implementation, which kept elements
and sub-circuits in two separate lists and silently ignored connections
that did not line up with ``len(elements) + len(subcircuits) - 1``.
"""

from enum import Enum
from typing import Dict, Iterator, List, Tuple, Union

import json
from pathlib import Path

import numpy as np

from .elements import (ELEMENT_SPECS, ElementType, element_impedance,
                       parallel, require_positive_frequency)


class Connection(Enum):
    SERIES = "series"
    PARALLEL = "parallel"


class CircuitElement:
    """A named leaf element, e.g. ``R1`` of type RESISTOR."""

    def __init__(self, elem_type: ElementType, name: str = None):
        self.type = elem_type
        self.name = name if name else elem_type.value

    @property
    def spec(self):
        return ELEMENT_SPECS[self.type]

    @property
    def params(self) -> List[str]:
        return list(self.spec.params)

    @property
    def defaults(self) -> List[float]:
        return list(self.spec.defaults)

    @property
    def bounds(self) -> List[Tuple[float, float]]:
        return list(self.spec.bounds)

    @property
    def units(self) -> List[str]:
        return list(self.spec.units)

    def impedance(self, f: np.ndarray, param_dict: Dict[str, float]) -> np.ndarray:
        values = {}
        for i, pname in enumerate(self.spec.params):
            key = f"{self.name}_{pname}"
            values[pname] = param_dict.get(key, self.spec.defaults[i])
        return element_impedance(self.type, f, values)

    def to_dict(self) -> dict:
        return {"kind": "element", "name": self.name, "type": self.type.value}

    @staticmethod
    def from_dict(d: dict) -> "CircuitElement":
        return CircuitElement(ElementType(d["type"]), d["name"])

    def __str__(self):
        return f"{self.type.value}({','.join(self.spec.params)})"


Child = Union[CircuitElement, "CircuitNode"]


class CircuitNode:
    """Ordered series/parallel combination of elements and sub-circuits."""

    def __init__(self):
        self.children: List[Child] = []
        self.connections: List[Connection] = []

    # ------------------------------------------------------------------ build
    def add(self, child: Child, connection: Connection = None):
        """Append a child.  For every child after the first a connection is
        required; for the first it must be omitted (None)."""
        if not isinstance(child, (CircuitElement, CircuitNode)):
            raise TypeError("child must be a CircuitElement or CircuitNode")
        if self.children:
            if connection is None:
                raise ValueError("A connection is required for every child "
                                 "after the first.")
            if not isinstance(connection, Connection):
                raise TypeError("connection must be a Connection")
            self.connections.append(connection)
        else:
            if connection is not None:
                raise ValueError("The first child takes no connection.")
        self.children.append(child)
        return child

    def add_element(self, elem: CircuitElement, connection: Connection = None):
        return self.add(elem, connection)

    def add_subcircuit(self, sub: "CircuitNode", connection: Connection = None):
        return self.add(sub, connection)

    def validate(self):
        if self.children and len(self.connections) != len(self.children) - 1:
            raise ValueError(
                f"Connection count ({len(self.connections)}) must be "
                f"len(children) - 1 ({len(self.children) - 1}).")
        for child in self.children:
            if isinstance(child, CircuitNode):
                if not child.children:
                    raise ValueError("Empty sub-circuit.")
                child.validate()

    @property
    def is_empty(self) -> bool:
        return not self.children

    # ------------------------------------------------------------- evaluation
    def impedance(self, f: np.ndarray, param_dict: Dict[str, float]) -> np.ndarray:
        f = require_positive_frequency(f)
        self.validate()
        if not self.children:
            return np.zeros_like(f, dtype=complex)
        total = self.children[0].impedance(f, param_dict)
        for conn, child in zip(self.connections, self.children[1:]):
            z = child.impedance(f, param_dict)
            total = total + z if conn == Connection.SERIES else parallel(total, z)
        return total

    # -------------------------------------------------------------- traversal
    def iter_elements(self) -> Iterator[CircuitElement]:
        for child in self.children:
            if isinstance(child, CircuitElement):
                yield child
            else:
                yield from child.iter_elements()

    def parameter_table(self) -> List[Tuple[str, float, Tuple[float, float], str]]:
        """Flat list of (full_name, default, (lower, upper), unit)."""
        table = []
        for elem in self.iter_elements():
            for i, pname in enumerate(elem.spec.params):
                table.append((f"{elem.name}_{pname}", elem.spec.defaults[i],
                              elem.spec.bounds[i], elem.spec.units[i]))
        return table

    def element_names(self) -> List[str]:
        return [elem.name for elem in self.iter_elements()]

    # --------------------------------------------------------- serialization
    def to_dict(self) -> dict:
        children = []
        for child in self.children:
            if isinstance(child, CircuitElement):
                children.append(child.to_dict())
            else:
                d = child.to_dict()
                d["kind"] = "node"
                children.append(d)
        return {
            "children": children,
            "connections": [c.value for c in self.connections],
        }

    @staticmethod
    def from_dict(d: dict) -> "CircuitNode":
        node = CircuitNode()
        children = d["children"]
        conns = [Connection(c) for c in d["connections"]]
        if children and len(conns) != len(children) - 1:
            raise ValueError("Malformed circuit dict: wrong connection count.")
        for i, cd in enumerate(children):
            if cd["kind"] == "element":
                child: Child = CircuitElement.from_dict(cd)
            else:
                child = CircuitNode.from_dict(cd)
            node.add(child, conns[i - 1] if i > 0 else None)
        return node

    def to_string(self) -> str:
        parts = []
        for i, child in enumerate(self.children):
            if isinstance(child, CircuitElement):
                parts.append(child.name)
            else:
                parts.append(f"({child.to_string()})")
            if i < len(self.connections):
                parts.append("-" if self.connections[i] == Connection.SERIES
                             else "||")
        return " ".join(parts)

    def __str__(self):
        return self.to_string()


# ----------------------------------------------------------------------
# Circuit template files (JSON)
# ----------------------------------------------------------------------
#
# A circuit file stores the circuit topology plus the current parameter
# state (initial value, bounds, fixed flag) for each element parameter:
#
# {
#   "format": "impedance-circuit",
#   "version": 1,
#   "circuit": { ...CircuitNode.to_dict()... },
#   "parameters": {
#       "R1_R": {"value": 10.0, "lower": 0.0, "upper": 1e15, "fixed": false},
#       ...
#   }
# }
#
# Parameters missing from the file fall back to the element defaults.

CIRCUIT_FILE_FORMAT = "impedance-circuit"
CIRCUIT_FILE_VERSION = 1

#: Parameter state entry: (value, lower, upper, fixed)
ParamState = Dict[str, Tuple[float, float, float, bool]]


def save_circuit_file(path, node: "CircuitNode",
                      param_state: ParamState = None):
    """Write a circuit template JSON file.

    param_state maps full parameter name ("<elem>_<param>") to
    (value, lower, upper, fixed).  Parameters not listed are written with
    their element defaults so the file is self-contained.
    """
    node.validate()
    param_state = dict(param_state or {})
    parameters = {}
    for full_name, default, (lo, hi), _unit in node.parameter_table():
        value, lower, upper, fixed = param_state.get(
            full_name, (default, lo, hi, False))
        parameters[full_name] = {
            "value": float(value), "lower": float(lower),
            "upper": float(upper), "fixed": bool(fixed),
        }
    payload = {
        "format": CIRCUIT_FILE_FORMAT,
        "version": CIRCUIT_FILE_VERSION,
        "circuit": node.to_dict(),
        "parameters": parameters,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def load_circuit_file(path) -> Tuple["CircuitNode", ParamState]:
    """Read a circuit template JSON file.

    Returns (node, param_state) where param_state maps full parameter name
    to (value, lower, upper, fixed), filled with element defaults for
    parameters not present in the file.
    """
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if payload.get("format") != CIRCUIT_FILE_FORMAT:
        raise ValueError(f"{path} is not an impedance circuit file "
                         f"(missing format='{CIRCUIT_FILE_FORMAT}').")
    version = payload.get("version", 0)
    if version > CIRCUIT_FILE_VERSION:
        raise ValueError(f"Unsupported circuit file version {version}.")
    node = CircuitNode.from_dict(payload["circuit"])
    node.validate()

    saved = payload.get("parameters", {})
    param_state: ParamState = {}
    for full_name, default, (lo, hi), _unit in node.parameter_table():
        entry = saved.get(full_name, {})
        param_state[full_name] = (
            float(entry.get("value", default)),
            float(entry.get("lower", lo)),
            float(entry.get("upper", hi)),
            bool(entry.get("fixed", False)),
        )
    return node, param_state
