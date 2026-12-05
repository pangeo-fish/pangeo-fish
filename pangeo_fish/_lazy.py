"""Import a module only when one of its attributes is first used.

``healpix_analyse`` (and ``torch`` behind it) takes about a second to import and most
of pangeo-fish never needs it, so the modules that use it at call time load it lazily.
"""

import importlib.util
import sys


def lazy_import(name):
    """Return module ``name``, executed on first attribute access."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)
    module = importlib.util.module_from_spec(spec)
    loader = importlib.util.LazyLoader(spec.loader)
    module.__spec__.loader = loader
    sys.modules[name] = module
    loader.exec_module(module)
    return module
