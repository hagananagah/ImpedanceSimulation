"""Render circuit trees as ASCII art for the terminal.

Examples
--------
``Rs + (Rct || Qg) + (Rrec || Qmu)`` renders as::

    --[Rs]----+--[Rct]--+----+--[Rrec]--+--
              |         |    |          |
              +--[Qg]---+    +--[Qmu]---+

Only ASCII characters (``-``, ``+``, ``|``) are used so the output is safe on
any terminal.
"""

from typing import List

from .circuit import CircuitElement, CircuitNode, Connection


class _Block:
    __slots__ = ("lines", "mid")

    def __init__(self, lines: List[str], mid: int):
        assert lines, "block must have at least one line"
        width = len(lines[0])
        assert all(len(line) == width for line in lines), \
            "block lines must have equal width"
        assert 0 <= mid < len(lines)
        self.lines = lines
        self.mid = mid  # row at which horizontal wires attach

    @property
    def width(self) -> int:
        return len(self.lines[0])

    @property
    def height(self) -> int:
        return len(self.lines)


def _element_block(name: str) -> _Block:
    return _Block([f"--[{name}]--"], 0)


def _center(lines: List[str], width: int) -> List[str]:
    return [line.center(width) for line in lines]


def _hcat(blocks: List[_Block]) -> _Block:
    """Series: join blocks left to right with '--' at the mid row."""
    mids = [b.mid for b in blocks]
    mid = max(mids)
    offsets = [mid - m for m in mids]
    height = max(off + b.height for off, b in zip(offsets, blocks))
    lines = []
    for r in range(height):
        row = ""
        for i, (b, off) in enumerate(zip(blocks, offsets)):
            if i > 0:
                row += "--" if r == mid else "  "
            if off <= r < off + b.height:
                row += b.lines[r - off]
            else:
                row += " " * b.width
        lines.append(row)
    return _Block(lines, mid)


def _vpar(blocks: List[_Block]) -> _Block:
    """Parallel: stack blocks vertically between two horizontal rails."""
    if len(blocks) == 1:
        return blocks[0]
    width = max(b.width for b in blocks)
    out = []
    last = len(blocks) - 1
    for i, b in enumerate(blocks):
        if i > 0:
            # rail-only row connecting this band to the previous one
            out.append("  | " + " " * width + " |  ")
        for j, line in enumerate(_center(b.lines, width)):
            if j == b.mid:
                out.append("--+-" + line + "-+--")
            else:
                rail = (j > b.mid and i < last) or (j < b.mid and i > 0)
                if rail:
                    out.append("  | " + line + " |  ")
                else:
                    out.append("    " + line + "    ")
    return _Block(out, blocks[0].mid)


def _render_child(child) -> _Block:
    if isinstance(child, CircuitElement):
        return _element_block(child.name)
    return _render_node(child)


def _render_node(node: CircuitNode) -> _Block:
    node.validate()
    blocks = [_render_child(c) for c in node.children]
    if len(blocks) == 1:
        return blocks[0]

    # Group runs of identical connections (both series and parallel are
    # associative), then fold the groups together strictly left to right,
    # which matches CircuitNode.impedance's evaluation order.
    runs: List[List[_Block]] = [[blocks[0]]]
    run_conns: List[Connection] = []
    for conn, block in zip(node.connections, blocks[1:]):
        if run_conns and conn == run_conns[-1]:
            runs[-1].append(block)
        else:
            runs.append([block])
            run_conns.append(conn)

    groups = []
    for run, conn in zip(runs, [None] + run_conns):
        if conn == Connection.PARALLEL:
            groups.append(_vpar(run))
        else:
            groups.append(_hcat(run) if len(run) > 1 else run[0])

    acc = groups[0]
    for conn, group in zip(run_conns, groups[1:]):
        acc = _vpar([acc, group]) if conn == Connection.PARALLEL \
            else _hcat([acc, group])
    return acc


def render_circuit(node: CircuitNode) -> str:
    """Render a circuit tree as an ASCII art string."""
    if node.is_empty:
        return "(empty circuit)"
    return "\n".join(_render_node(node).lines)
