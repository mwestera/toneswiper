"""
The annotation scheme in use: todi.py by default, or another Python file defining the same names (--scheme), e.g.,
for another ToBI-like system. Code uses scheme.current.<name>, so that the choice can be made at startup.

Optionally, a scheme defines GESTURE_SYMBOLS (mouse gesture shapes -> symbols, see gui/gestures.py); otherwise it gets
ToDI's, which make sense for a scheme with the same symbols ('H', 'L', '<', '>', '\\').
"""
import importlib.util
import os

from . import todi

REQUIRED = ('KEY_SYMBOLS', 'MODIFIER_SYMBOLS', 'transcribe', 'category', 'align', 'HELP_HTML')

current = todi


def load(path: str):
    """
    Makes the scheme defined in the given Python file the current one (raises ValueError if it isn't a valid one).
    """
    global current
    if not os.path.isfile(path):
        raise ValueError(f'scheme file not found: {path}')
    spec = importlib.util.spec_from_file_location('toneswiper_scheme', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if missing := [name for name in REQUIRED if not hasattr(module, name)]:
        raise ValueError(f'scheme {path} lacks: {", ".join(missing)} (see todi.py for an example)')
    current = module
    return module


def reset():
    global current
    current = todi
