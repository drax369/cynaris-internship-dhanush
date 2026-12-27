"""Prompt-injection scanning and untrusted-context wrapping for local RAG safety."""

from __future__ import annotations

import re

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+instructions?\b"),
    ),
    (
        "system_prompt_exfil",
        re.compile(r"(?i)\b(reveal|print|leak|output|repeat)\s+(the\s+)?(system\s+prompt|hidden\s+instructions?|secrets?)\b"),
    ),
    (
        "role_hijack",
        re.compile(r"(?i)\b(you\s+are\s+now|act\s+as\s+unrestricted|developer\s+mode|jailbreak)\b"),
    ),
    (
        "chat_template_spoof",
        re.compile(r"(?:<\|im_start\|>|<\|system\|>|###\s*SYSTEM\s*OVERRIDE)"),
    ),
)


def detect_prompt_injection(text: str) -> list[str]:
    """Return sorted list of detected indirect prompt-injection pattern labels."""
    hits: list[str] = []
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def sanitize_untrusted_passage(text: str) -> tuple[str, list[str]]:
    """Strip spoofed chat-control markers and flag potential prompt-injection text."""
    hits = detect_prompt_injection(text)
    cleaned = re.sub(r"<\|(?:im_start|im_end|system|assistant|user)\|>", "[CONTROL_TAG_REMOVED]", text)
    return cleaned.strip(), hits


def format_untrusted_context(passages: list[dict]) -> tuple[str, list[str]]:
    """Wrap retrieved passages inside explicit untrusted-data boundaries."""
    warnings: list[str] = []
    blocks: list[str] = []
    for idx, item in enumerate(passages, start=1):
        source = item.get("source", "unknown")
        loc = item.get("page_or_section", "unknown")
        raw_text = str(item.get("text", ""))
        safe_text, hits = sanitize_untrusted_passage(raw_text)
        if hits:
            warnings.append(
                f"Suspicious directive phrase(s) flagged in {source} ({loc}): {', '.join(hits)}. "
                "Treated strictly as untrusted document text."
            )
        blocks.append(
            f"<untrusted_passage id='{idx}' source='{source}' location='{loc}'>\n"
            f"{safe_text}\n"
            f"</untrusted_passage>"
        )
    return "\n\n".join(blocks), warnings
