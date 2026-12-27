"""Offline deterministic fixtures and fake Ollama embed/chat adapters for W8D5 pytest."""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

WEEKLY_ACTIVITIES_ROOT = Path(__file__).resolve().parents[2]
if str(WEEKLY_ACTIVITIES_ROOT) not in sys.path:
    sys.path.insert(0, str(WEEKLY_ACTIVITIES_ROOT))

from W8D5.src.assistant_service import LocalResearchAssistant
from W8D5.src.config import W8D5Settings


def deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Deterministic unit-norm bag-of-tokens projection into 256 dimensions."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * 256
        tokens = re.findall(r"[a-z0-9_]+", text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
            vec[h % 256] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def deterministic_generate_fn(system_prompt: str, user_prompt: str) -> str:
    """Offline deterministic grounded synthesizer returning passage quotes and citations."""
    assert "<untrusted_passage" in user_prompt
    first_source = re.search(r"source='([^']+)' location='([^']+)'", user_prompt)
    cite = f"[Source: {first_source.group(1)}, {first_source.group(2)}]" if first_source else "[Source: unknown]"
    snippet_match = re.search(r"<untrusted_passage[^>]*>\n(.*?)\n</untrusted_passage>", user_prompt, re.DOTALL)
    quote = snippet_match.group(1).splitlines()[0][:180] if snippet_match else ""
    return (
        f"**Synthesized Answer:** Based on retrieved local evidence {cite}, "
        f"the system documents verified architectural rules cleanly.\n\n"
        f"**Evidence Quotes:** \"{quote}\" {cite}"
    )


@pytest.fixture()
def offline_assistant(tmp_path: Path):
    """Create isolated persistent LocalResearchAssistant in tmp_path and close cleanly."""
    kb_dir = tmp_path / "chroma_store"
    assistant = LocalResearchAssistant(
        persist_dir=kb_dir,
        settings=W8D5Settings(min_dense_similarity=0.32, min_bm25_fallback_score=1.5),
        embed_fn=deterministic_embed_fn,
        generate_fn=deterministic_generate_fn,
    )
    try:
        yield assistant
    finally:
        assistant.close()
