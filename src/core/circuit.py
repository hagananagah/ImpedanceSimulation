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
                parts.append("+" if self.connections[i] == Connection.SERIES
                             else "||")
        return " ".join(parts)

    def simplified(self) -> "CircuitNode":
        """Return an equivalent tree with redundant nesting removed.

        * a sub-circuit with a single child is replaced by that child;
        * a sub-circuit whose internal connections are all equal to the
          connection attaching it to the parent is merged into the parent
          (series and parallel are both associative here, and children are
          evaluated left to right, so the flattening is impedance-exact).

        Useful for displaying trees rebuilt from a wiring netlist, which
        tend to carry layers of single-child wrapper nodes.
        """
        out = CircuitNode()
        for i, child in enumerate(self.children):
            conn = self.connections[i - 1] if i > 0 else None
            if isinstance(child, CircuitNode):
                child = child.simplified()
                if len(child.children) == 1:
                    out.add(child.children[0], conn)
                    continue
                same = child.connections[0]
                if (child.connections
                        and all(c == same for c in child.connections)
                        and (conn == same
                             or (conn is None  # first child: only safe when
                                 and all(c == same           # the whole parent
                                         for c in self.connections)))):
                    for sub in child.children:
                        out.add(sub, same if out.children else None)
                    continue
            out.add(child, conn)
        return out

    def __str__(self):
        return self.to_string()
