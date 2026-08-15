"""Core, UI-independent impedance analysis package."""

from .ascii import render_circuit
from .circuit import CircuitElement, CircuitNode, Connection
from .circuitio import (CIRCUIT_FILE_SUFFIX, DEFAULT_CIRCUIT_DIR,
                        CircuitFileError, ParamState,
                        circuit_to_expression, infer_element_type,
                        load_circuit_file, parse_circuit_expression,
                        parse_expression_inferred, read_circuit_payload,
                        resolve_circuit_path, save_circuit_file)
from .dataio import (RESULT_FILE_SUFFIX, format_result_text,
                     load_impedance_data, read_result_file, save_fit_curve,
                     write_result_file)
from .elements import (ELEMENT_SPECS, ElementType, element_impedance,
                       parallel)
from .fitting import (FitConfig, FitResult, WeightSpec, fit_impedance,
                      goodness_of_fit)
from .models import (CUSTOM_MODEL_KEY, CUSTOM_MODEL_LABEL,
                     PREDEFINED_MODELS, QUICK_FIT_PRESETS, PredefinedModel,
                     QuickFitPreset, model_classic, model_extended)
from .netlist import (build_circuit_from_netlist, element_terminal,
                      port_terminal, terminal_owner, wires_for_circuit)

__all__ = [
    "CircuitElement", "CircuitNode", "Connection",
    "ElementType", "ELEMENT_SPECS", "element_impedance", "parallel",
    "load_impedance_data", "save_fit_curve", "format_result_text",
    "write_result_file", "read_result_file", "RESULT_FILE_SUFFIX",
    "FitConfig", "FitResult", "WeightSpec", "fit_impedance",
    "goodness_of_fit",
    "PREDEFINED_MODELS", "CUSTOM_MODEL_KEY", "CUSTOM_MODEL_LABEL",
    "QUICK_FIT_PRESETS", "PredefinedModel", "QuickFitPreset",
    "model_classic", "model_extended",
    "build_circuit_from_netlist", "element_terminal", "port_terminal",
    "terminal_owner", "wires_for_circuit",
    "load_circuit_file", "save_circuit_file", "read_circuit_payload",
    "resolve_circuit_path", "parse_circuit_expression",
    "parse_expression_inferred", "infer_element_type",
    "circuit_to_expression", "CircuitFileError", "ParamState",
    "CIRCUIT_FILE_SUFFIX", "DEFAULT_CIRCUIT_DIR",
    "render_circuit",
]
