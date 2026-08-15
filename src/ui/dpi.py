"""High-DPI display support for the Tk GUI.

On Windows, displays often run with 125%/150%/... desktop scaling.  A Tk
application that is not DPI aware gets bitmap-scaled by the OS (blurry),
and fixed pixel sizes drift apart from point-sized fonts so that labels
and buttons can end up clipped.  ``enable_dpi_awareness`` opts the process
into per-monitor DPI awareness before any window exists, and
``display_scale`` derives the Tk scaling factor from the real display DPI
so point-sized fonts render at the correct physical size.  Fixed pixel
sizes in the UI go through ``sc`` so they grow together with the fonts.
"""

import sys

_SCALE = 1.0


def enable_dpi_awareness():
    """Opt the process into DPI awareness; call before creating windows."""
    if sys.platform != "win32":
        return
    import ctypes
    try:  # Windows 10 1703+: per-monitor v2
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except (AttributeError, OSError):
        pass
    try:  # Windows Vista+: per-monitor (system) awareness
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


def display_scale(root) -> float:
    """Apply Tk scaling for the display; return the factor (1.0 = 96 DPI)."""
    global _SCALE
    scale = 1.0
    if sys.platform == "win32":
        try:
            import ctypes
            scale = ctypes.windll.user32.GetDpiForSystem() / 96.0
        except (AttributeError, OSError):
            scale = 1.0
    if scale <= 0:
        scale = 1.0
    try:
        root.tk.call("tk", "scaling", scale * 96.0 / 72.0)
    except Exception:
        pass
    _SCALE = scale
    return scale


def sc(pixels):
    """Scale a fixed pixel size by the display factor."""
    return max(1, round(pixels * _SCALE))
