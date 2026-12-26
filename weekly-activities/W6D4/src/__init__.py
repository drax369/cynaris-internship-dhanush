"""W6D4 RAG Pipeline: LangChain + ChromaDB package."""

import sys
from pathlib import Path

_DAY_DIR = Path(__file__).resolve().parents[1]
_WEEKLY_DIR = _DAY_DIR.parent
for _p in (str(_DAY_DIR), str(_WEEKLY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))
