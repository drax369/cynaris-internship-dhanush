"""W5D6 LLM Cost Optimisation: Token Economics, Compression, Caching, Routing & Dashboard."""

import sys
from pathlib import Path

_DAY_DIR = Path(__file__).resolve().parents[1]
_WEEKLY_DIR = _DAY_DIR.parent
for _p in (str(_DAY_DIR), str(_WEEKLY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
