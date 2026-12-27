import sys
from pathlib import Path

_WEEKLY_DIR = Path(__file__).resolve().parents[2]
if str(_WEEKLY_DIR) not in sys.path:
    sys.path.insert(0, str(_WEEKLY_DIR))

from W7_shared.ollama_client import configure_haystack_runtime

configure_haystack_runtime()
