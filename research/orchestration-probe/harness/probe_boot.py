"""Load the app's egress guard by its path, standard library only.

``app/backend/hugin/core/egress.py`` imports nothing but the standard library, so a
candidate's venv can run the app's own guard without the app's package or its
dependencies. It is registered as the module ``hugin_egress``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

EGRESS_PATH = Path("app/backend/hugin/core/egress.py")


def load_egress(repo: Path) -> ModuleType:
    if "hugin_egress" in sys.modules:
        return sys.modules["hugin_egress"]
    spec = importlib.util.spec_from_file_location("hugin_egress", repo / EGRESS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {repo / EGRESS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["hugin_egress"] = module
    spec.loader.exec_module(module)
    return module
