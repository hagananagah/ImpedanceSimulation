"""Input aliases for renamed predefined-model parameters.

An exact parameter name always wins.  Aliases only resolve when their new
name exists, so custom circuits keep their own parameter names and types.
These aliases rename CPE/local-response parameters; they do not convert a
legacy semi-infinite Warburg model into a finite-diffusion model.
"""


LEGACY_PARAMETER_ALIASES = {
    "C_g": "Q_g",
    "C_mu": "Q_mu",
    "C_gb": "Q_c",
    "R_gb": "R_c",
    "n_gb": "n_c",
}


def resolve_parameter_name(name, available):
    """Return an existing exact name or its existing canonical alias."""
    if name in available:
        return name
    target = LEGACY_PARAMETER_ALIASES.get(name)
    return target if target in available else name


def resolve_parameter_mapping(mapping, available, what):
    """Canonicalize one set of overrides, rejecting ambiguous aliases."""
    resolved = {}
    sources = {}
    for name, value in mapping.items():
        target = resolve_parameter_name(name, available)
        if target in resolved:
            raise ValueError(
                f"duplicate {what} for '{target}': "
                f"'{sources[target]}' and '{name}'")
        resolved[target] = value
        sources[target] = name
    return resolved
