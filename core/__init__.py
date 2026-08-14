"""Core, UI-independent impedance analysis package."""

from .circuit import (CircuitElement, CircuitNode, Connection,
                      load_circuit_file, save_circuit_file)
from .dataio import (format_result_text, load_impedance_data,
                     save_fit_curve)
from .elements import (ELEMENT_SPECS, ElementType, element_impedance,
                       parallel)
from .fitting import (FitConfig, FitResult, WeightSpec, fit_impedance,
                      goodness_of_fit)
from .models import (CUSTOM_MODEL_KEY, CUSTOM_MODEL_LABEL,
                     PREDEFINED_MODELS, QUICK_FIT_PRESETS, PredefinedModel,
                     QuickFitPreset, model_classic, model_extended)

__all__ = [
    "CircuitElement", "CircuitNode", "Connection",
    "ElementType", "ELEMENT_SPECS", "element_impedance", "parallel",
    "load_impedance_data", "save_fit_curve", "format_result_text",
    "FitConfig", "FitResult", "WeightSpec", "fit_impedance",
    "goodness_of_fit",
    "PREDEFINED_MODELS", "CUSTOM_MODEL_KEY", "CUSTOM_MODEL_LABEL",
    "QUICK_FIT_PRESETS", "PredefinedModel", "QuickFitPreset",
    "model_classic", "model_extended",
]
