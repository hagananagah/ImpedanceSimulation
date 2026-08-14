"""Build a :class:`CircuitNode` from a wiring netlist.

The graphical editor draws elements with two terminals (``left``/``right``),
two external ports, and wires connecting terminals.  This module reduces the
resulting node/edge graph to a series/parallel circuit tree by repeatedly

* collapsing parallel edges (multiple elements between the same node pair),
* collapsing degree-2 nodes (series connection of the two incident edges),

until only the two port nodes remain.  A circuit that cannot be reduced this
way contains a non series-parallel structure (e.g. a bridge) and raises a
``ValueError``.

Terminal naming convention (shared with the graphical editor)::

    term_<element_id>_left / term_<element_id>_right / term_<port_id>_port
"""

from typing import Dict, Iterable, List, Tuple

from .circuit import CircuitElement, CircuitNode, Connection

LEFT = "left"
RIGHT = "right"
PORT = "port"


def element_terminal(elem_id: str, side: str) -> str:
    return f"term_{elem_id}_{side}"


def port_terminal(port_id: str) -> str:
    return f"term_{port_id}_{PORT}"


def terminal_owner(term: str) -> str:
    """Element/port id encoded in a terminal label."""
    parts = term.split("_")
    if len(parts) >= 3:
        return parts[1]
    raise ValueError(f"Malformed terminal label '{term}'")


def build_circuit_from_netlist(
        elements: Dict[str, CircuitElement],
        wires: Iterable[Tuple[str, str]],
        ports: Iterable[str]) -> CircuitNode:
    """Reduce a netlist to a series/parallel :class:`CircuitNode`.

    Parameters
    ----------
    elements : element id -> CircuitElement
    wires : iterable of (terminal_a, terminal_b) connections
    ports : iterable of the two external port ids
    """
    ports = list(ports)

    # ------------------------------------------------------- union the wires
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

    for elem_id in elements:
        parent[element_terminal(elem_id, LEFT)] = element_terminal(elem_id, LEFT)
        parent[element_terminal(elem_id, RIGHT)] = element_terminal(elem_id, RIGHT)
    for port_id in ports:
        parent[port_terminal(port_id)] = port_terminal(port_id)
    for a, b in wires:
        if a in parent and b in parent:
            union(a, b)

    elem_nodes = {eid: (find(element_terminal(eid, LEFT)),
                        find(element_terminal(eid, RIGHT)))
                  for eid in elements}
    port_nodes = {find(port_terminal(pid)) for pid in ports}
    if len(port_nodes) != 2:
        raise ValueError(
            f"The circuit must have exactly two distinct port nodes, "
            f"found {len(port_nodes)} (ports: {', '.join(ports) or 'none'}).")

    all_nodes = set(port_nodes)
    for l, r in elem_nodes.values():
        all_nodes.add(l)
        all_nodes.add(r)

    edges: Dict[Tuple[str, str], List[str]] = {}
    for eid, (l, r) in elem_nodes.items():
        key = (min(l, r), max(l, r))
        edges.setdefault(key, []).append(eid)

    # ------------------------------------------------------- graph reduction
    virtual: Dict[str, CircuitNode] = {}
    counter = [0]

    def as_node(item: str) -> CircuitNode:
        """Wrap an element or virtual id into a single-child view."""
        if item in virtual:
            return virtual[item]
        node = CircuitNode()
        node.add(elements[item])
        return node

    def combine(items: List[str], conn: Connection) -> CircuitNode:
        node = CircuitNode()
        for k, item in enumerate(items):
            child = virtual[item] if item in virtual else None
            if child is None:
                node.add(elements[item], conn if k > 0 else None)
            else:
                node.add(child, conn if k > 0 else None)
        return node

    def make_virtual(prefix: str, node: CircuitNode) -> str:
        counter[0] += 1
        vid = f"{prefix}{counter[0]}"
        virtual[vid] = node
        return vid

    def edge_key(n1, n2):
        return (min(n1, n2), max(n1, n2))

    def reduce_graph(nodes, edges):
        # Base case: only the two port nodes left -> everything in parallel.
        if len(nodes) == 2:
            all_items = [item for items in edges.values() for item in items]
            return combine(all_items, Connection.PARALLEL)

        # 1) parallel collapse: more than one edge between the same nodes
        for (n1, n2), items in edges.items():
            if len(items) > 1:
                vid = make_virtual("P", combine(items, Connection.PARALLEL))
                new_edges = {k: v for k, v in edges.items() if k != (n1, n2)}
                new_edges[edge_key(n1, n2)] = [vid]
                return reduce_graph(nodes, new_edges)

        # 2) series collapse: a degree-2 node joins exactly two edges.
        # Port nodes are excluded: they are the external terminals and must
        # survive to the end, otherwise a port in the middle of a series
        # path would be folded into the chain (wrong topology).
        degree = {n: 0 for n in nodes}
        for (n1, n2), items in edges.items():
            degree[n1] += len(items)
            degree[n2] += len(items)
        for node in nodes:
            if node in port_nodes or degree[node] != 2:
                continue
            incident = [((n1, n2), items) for (n1, n2), items in edges.items()
                        if n1 == node or n2 == node]
            if len(incident) != 2:
                continue
            (e1_key, e1_items), (e2_key, e2_items) = incident
            other1 = e1_key[0] if e1_key[1] == node else e1_key[1]
            other2 = e2_key[0] if e2_key[1] == node else e2_key[1]

            series = CircuitNode()
            series.add(combine(e1_items, Connection.PARALLEL))
            series.add(combine(e2_items, Connection.PARALLEL),
                       Connection.SERIES)
            vid = make_virtual("S", series)

            new_edges = {k: v for k, v in edges.items()
                         if k not in (e1_key, e2_key)}
            new_key = edge_key(other1, other2)
            new_edges.setdefault(new_key, []).append(vid)
            new_nodes = set(nodes)
            new_nodes.discard(node)
            return reduce_graph(new_nodes, new_edges)

        raise ValueError("The circuit contains a non series-parallel "
                         "structure and cannot be parsed.")

    if not elements:
        raise ValueError("The circuit is empty.")
    return reduce_graph(all_nodes, edges)


def wires_for_circuit(node: CircuitNode,
                      port_ids: Tuple[str, str] = ("PORT1", "PORT2")
                      ) -> List[Tuple[str, str]]:
    """Generate a wiring netlist that reproduces the circuit tree ``node``.

    The returned wires connect element/port terminals such that
    :func:`build_circuit_from_netlist` reduces them back to an equivalent
    circuit.  Connections inside a node are folded left-to-right, matching
    the evaluation order of :meth:`CircuitNode.impedance`, so nodes with
    mixed series/parallel connections are supported.  This is used by the
    graphical editor to render a circuit tree as an auto-wired canvas.
    """
    wires: List[Tuple[str, str]] = []

    def emit(child) -> Tuple[str, str]:
        """Append the child's internal wires; return its (in, out) terminal."""
        if isinstance(child, CircuitElement):
            return (element_terminal(child.name, LEFT),
                    element_terminal(child.name, RIGHT))
        terms = [emit(c) for c in child.children]
        acc_in, acc_out = terms[0]
        for conn, (cin, cout) in zip(child.connections, terms[1:]):
            if conn == Connection.SERIES:
                wires.append((acc_out, cin))
                acc_out = cout
            else:
                wires.append((acc_in, cin))
                wires.append((acc_out, cout))
        return acc_in, acc_out

    if node.is_empty:
        return wires
    in_term, out_term = emit(node)
    wires.append((port_terminal(port_ids[0]), in_term))
    wires.append((out_term, port_terminal(port_ids[1])))
    return wires
