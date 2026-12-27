"""Human-editable circuit template files (``.ckt``, YAML subset).

A ``.ckt`` file describes ONLY the reusable circuit: element types, the
series/parallel topology as a small expression, and (optionally) the initial
values / bounds / fixed flags of the element parameters.  It never contains
measurement data or fit results -- those live in separate result files (see
``core.dataio.write_result_file``).

File format (YAML; ``#`` starts a comment)::

    name: classic
    description: Rs + (Rct || Qg) + (Rrec || Qmu)

    elements:            # element name -> type code (R, C, L, Q, W, WF, WS)
      Rs: R
      Rct: R
      Qg: Q
      Rrec: R
      Qmu: Q

    circuit: Rs + (Rct || Qg) + (Rrec || Qmu)
      # '+' connects in series, '||' (or '|') in parallel; parallel binds
      # tighter than series; parentheses group sub-circuits.

    parameters:          # optional; element defaults apply when omitted
      Rs_R: 10           # shorthand: initial value only
      Qg_Q: {value: 1.0e-8, lower: 1.0e-20, upper: 0.1}
      Qg_n: {value: 0.9, lower: 0.5, upper: 1.0, fixed: false}

The graphical editor additionally stores a ``layout`` section (canvas
geometry and wires); it is optional and ignored by non-GUI readers.

Default circuits shipped with the program live in ``DEFAULT_CIRCUIT_DIR``
(``src/circuit``).
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

from .circuit import CircuitElement, CircuitNode, Connection
from .elements import ELEMENT_SPECS, ElementType

CIRCUIT_FILE_FORMAT = "impedance-circuit"
CIRCUIT_FILE_VERSION = 1
CIRCUIT_FILE_SUFFIX = ".ckt"

#: Directory with the bundled default circuit files (src/circuit).
DEFAULT_CIRCUIT_DIR = Path(__file__).resolve().parent.parent / "circuit"

#: Parameter state entry: name -> (value, lower, upper, fixed)
ParamState = Dict[str, Tuple[float, float, float, bool]]


class CircuitFileError(ValueError):
    """Raised when a .ckt file is malformed."""


# ----------------------------------------------------------------------
# topology expression <-> circuit tree
# ----------------------------------------------------------------------

def _tokenize(expr: str):
    tokens = []
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch == "|":
            if expr[i:i + 2] == "||":
                tokens.append("||")
                i += 2
            else:
                tokens.append("||")
                i += 1
        elif ch in "+()":
            tokens.append(ch)
            i += 1
        elif ch.isalnum() or ch in "_.":
            j = i
            while j < len(expr) and (expr[j].isalnum() or expr[j] in "_."):
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            raise CircuitFileError(
                f"Unexpected character '{ch}' in circuit expression.")
    tokens.append("<end>")
    return tokens


def parse_circuit_expression(expr: str,
                             element_types: Dict[str, ElementType]
                             ) -> CircuitNode:
    """Parse a topology expression into a :class:`CircuitNode`.

    ``+`` = series, ``||`` (or ``|``) = parallel (binds tighter), parentheses
    group sub-circuits.  Every name must be declared in ``element_types`` and
    is used exactly once.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise CircuitFileError("Missing or empty 'circuit' expression.")
    tokens = _tokenize(expr.strip())
    used = set()
    pos = [0]

    def peek():
        return tokens[pos[0]]

    def advance():
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def parse_series() -> CircuitNode:
        first = parse_parallel()
        node_children = [first]
        conns = []
        while peek() == "+":
            advance()
            node_children.append(parse_parallel())
            conns.append(Connection.SERIES)
        node = CircuitNode()
        for k, child in enumerate(node_children):
            node.add(child, conns[k - 1] if k > 0 else None)
        return node

    def parse_parallel() -> CircuitNode:
        first = parse_factor()
        children = [first]
        conns = []
        while peek() == "||":
            advance()
            children.append(parse_factor())
            conns.append(Connection.PARALLEL)
        if len(children) == 1:
            node = CircuitNode()
            node.add(children[0])
            return node
        node = CircuitNode()
        for k, child in enumerate(children):
            node.add(child, conns[k - 1] if k > 0 else None)
        return node

    def parse_factor() -> CircuitNode:
        tok = peek()
        if tok == "(":
            advance()
            sub = parse_series()
            if advance() != ")":
                raise CircuitFileError("Missing ')' in circuit expression.")
            wrapper = CircuitNode()
            wrapper.add(sub)
            return wrapper
        if tok in ("+", "||", ")", "<end>"):
            raise CircuitFileError(
                f"Unexpected '{tok}' in circuit expression "
                f"(expected an element name or '(').")
        advance()
        if tok not in element_types:
            raise CircuitFileError(
                f"Element '{tok}' is used in the circuit expression but not "
                f"declared in the 'elements' section.")
        if tok in used:
            raise CircuitFileError(
                f"Element '{tok}' is used more than once in the circuit "
                f"expression.")
        used.add(tok)
        leaf = CircuitNode()
        leaf.add(CircuitElement(element_types[tok], tok))
        return leaf

    root_wrapper = parse_series()
    if peek() != "<end>":
        raise CircuitFileError(
            f"Trailing content '{peek()}' in circuit expression.")

    # Unwrap the single-child wrapper nodes introduced by the grammar.
    def unwrap(node: CircuitNode):
        new_children = []
        for child in node.children:
            if isinstance(child, CircuitNode):
                child = unwrap(child)
                if len(child.children) == 1:
                    only = child.children[0]
                    new_children.append(only)
                    if isinstance(only, CircuitNode):
                        continue
                    continue
            new_children.append(child)
        node.children = new_children
        return node

    root = unwrap(root_wrapper)

    unused = set(element_types) - used
    if unused:
        raise CircuitFileError(
            f"Declared element(s) not used in the circuit expression: "
            f"{', '.join(sorted(unused))}")
    root.validate()
    return root


#: Type-code prefixes accepted by :func:`infer_element_type`, longest first
#: so that "WS1" and "WF1" are not mistaken for the canonical finite W.
_TYPE_PREFIXES = ("WS", "WF", "R", "C", "L", "Q", "W")


def infer_element_type(name: str) -> ElementType:
    """Infer an element's type from its prefix (R, C, L, Q, W, WF or WS).

    Raises CircuitFileError for names that start with anything else.
    """
    for code in _TYPE_PREFIXES:
        if name.startswith(code):
            return ElementType(code)
    raise CircuitFileError(
        f"Cannot infer the element type of '{name}': element names must "
        f"start with a type letter (R, C, L, Q, W, WF or WS).")


def parse_expression_inferred(expr: str) -> CircuitNode:
    """Parse a topology expression, inferring each element's type from its
    name prefix.  Used by the interactive text editor, where the expression
    stands alone without an 'elements' declaration section.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise CircuitFileError("Empty circuit expression.")
    names = [t for t in _tokenize(expr.strip())
             if t not in ("+", "||", "(", ")", "<end>")]
    element_types = {}
    for name in names:
        if name not in element_types:
            element_types[name] = infer_element_type(name)
    return parse_circuit_expression(expr, element_types)


def circuit_to_expression(node: CircuitNode) -> str:
    """Serialize a circuit tree to the expression syntax (round-trip safe).

    Single-child wrapper nodes (produced e.g. by the netlist reduction) are
    transparent and add no parentheses.
    """
    node.validate()

    # transparent top-level wrappers add no parentheses
    while len(node.children) == 1 and isinstance(node.children[0],
                                                 CircuitNode):
        node = node.children[0]

    def render(n: CircuitNode) -> str:
        parts = []
        for i, child in enumerate(n.children):
            if isinstance(child, CircuitElement):
                parts.append(child.name)
            else:
                sub = render(child)
                if len(child.children) > 1:
                    sub = f"({sub})"
                parts.append(sub)
            if i < len(n.connections):
                parts.append("+" if n.connections[i] == Connection.SERIES
                             else "||")
        return " ".join(parts)

    return render(node)


# ----------------------------------------------------------------------
# file I/O
# ----------------------------------------------------------------------

def _fmt_number(x: float) -> str:
    """Format a float so YAML parses it back as a float (dot before exp)."""
    s = f"{float(x):.6g}"
    if "e" in s and "." not in s.split("e")[0]:
        mantissa, exp = s.split("e")
        s = f"{mantissa}.0e{exp}"
    if s in ("inf", "-inf"):
        s = ".inf" if s == "inf" else "-.inf"
    return s


def save_circuit_file(path, node: CircuitNode, param_state: ParamState = None,
                      name: str = None, description: str = None,
                      layout: dict = None):
    """Write a human-editable .ckt circuit template.

    param_state maps full parameter name ("<element>_<param>") to
    (value, lower, upper, fixed); missing parameters are written with their
    element defaults so the file is self-contained.  ``layout`` (canvas
    geometry from the graphical editor) is stored verbatim when given.
    """
    node.validate()
    param_state = dict(param_state or {})

    lines = [
        "# Impedance circuit template (format version "
        f"{CIRCUIT_FILE_VERSION})",
        "# elements: name -> type code (R, C, L, Q, W, WF, WS)",
        "# circuit:  '+' series, '||' parallel (binds tighter), "
        "'(...)' groups",
        "# parameters: '<element>_<param>' -> value/lower/upper/fixed "
        "(optional)",
    ]
    import json
    if name:
        lines.append(f"name: {json.dumps(str(name))}")
    if description:
        lines.append(f"description: {json.dumps(str(description))}")

    lines.append("")
    lines.append("elements:")
    for elem in node.iter_elements():
        lines.append(f"  {elem.name}: {elem.type.value}")

    lines.append("")
    lines.append(f"circuit: {json.dumps(circuit_to_expression(node))}")

    lines.append("")
    lines.append("parameters:")
    for full_name, default, (lo, hi), _unit in node.parameter_table():
        value, lower, upper, fixed = param_state.get(
            full_name, (default, lo, hi, False))
        entry = (f"{{value: {_fmt_number(value)}, "
                 f"lower: {_fmt_number(lower)}, upper: {_fmt_number(upper)}")
        if fixed:
            entry += ", fixed: true"
        entry += "}"
        lines.append(f"  {full_name}: {entry}")

    text = "\n".join(lines) + "\n"
    if layout:
        text += "\n" + yaml.safe_dump({"layout": layout}, sort_keys=False)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _coerce_float(value, what: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise CircuitFileError(f"Invalid number for {what}: {value!r}")


def read_circuit_payload(path) -> dict:
    """Read and validate a .ckt file, returning the raw mapping (including
    the optional ``layout`` section)."""
    path = Path(path)
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CircuitFileError(f"{path}: YAML error: {exc}")
    if not isinstance(payload, dict):
        raise CircuitFileError(f"{path}: not a circuit file (expected a "
                               f"mapping at the top level).")
    if "elements" not in payload or "circuit" not in payload:
        raise CircuitFileError(f"{path}: a circuit file needs 'elements' "
                               f"and 'circuit' sections.")
    return payload


def _parse_elements(section) -> Dict[str, ElementType]:
    if not isinstance(section, dict) or not section:
        raise CircuitFileError("The 'elements' section must be a non-empty "
                               "mapping of name -> type code.")
    types = {}
    for name, code in section.items():
        name = str(name)
        try:
            types[name] = ElementType(str(code))
        except ValueError:
            valid = ", ".join(t.value for t in ElementType)
            raise CircuitFileError(
                f"Unknown type code '{code}' for element '{name}' "
                f"(valid: {valid}).")
    return types


def load_circuit_file(path) -> Tuple[CircuitNode, ParamState]:
    """Load a .ckt circuit template.

    Returns (node, param_state); param_state maps full parameter name to
    (value, lower, upper, fixed), filled with element defaults for
    parameters not present in the file.
    """
    payload = read_circuit_payload(path)
    element_types = _parse_elements(payload["elements"])
    node = parse_circuit_expression(str(payload["circuit"]), element_types)

    raw_params = payload.get("parameters") or {}
    if not isinstance(raw_params, dict):
        raise CircuitFileError("The 'parameters' section must be a mapping.")
    known = {row[0]: row for row in node.parameter_table()}
    param_state: ParamState = {}
    for full_name, default, (lo, hi), _unit in node.parameter_table():
        if full_name not in raw_params:
            param_state[full_name] = (default, lo, hi, False)
            continue
        entry = raw_params[full_name]
        if isinstance(entry, dict):
            param_state[full_name] = (
                _coerce_float(entry.get("value", default),
                              f"{full_name}.value"),
                _coerce_float(entry.get("lower", lo), f"{full_name}.lower"),
                _coerce_float(entry.get("upper", hi), f"{full_name}.upper"),
                bool(entry.get("fixed", False)),
            )
        else:  # shorthand: plain initial value
            param_state[full_name] = (
                _coerce_float(entry, full_name), lo, hi, False)
    unknown = set(map(str, raw_params)) - set(known)
    if unknown:
        raise CircuitFileError(
            f"Unknown parameter(s) in file: {', '.join(sorted(unknown))} "
            f"(available: {', '.join(known)})")
    return node, param_state


def resolve_circuit_path(name_or_path) -> Path:
    """Resolve a circuit name or path: as given, else inside
    ``DEFAULT_CIRCUIT_DIR`` (with optional ``.ckt`` suffix)."""
    path = Path(name_or_path)
    if path.is_file():
        return path
    candidate = DEFAULT_CIRCUIT_DIR / name_or_path
    if candidate.suffix == "":
        candidate = candidate.with_suffix(CIRCUIT_FILE_SUFFIX)
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Circuit file '{name_or_path}' not found (also tried "
        f"'{candidate}').")

