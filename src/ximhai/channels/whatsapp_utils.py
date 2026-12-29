"""Pure WhatsApp formatting and phone normalization helpers."""

from __future__ import annotations

WA_MAX_CHARS = 4000


def normalize_mx_phone(number: str) -> str:
    """Meta delivers `521XXXXXXXXXX`, while the Send API expects `52XXXXXXXXXX`."""
    if number.startswith("521") and len(number) == 13:
        return "52" + number[3:]
    return number


def split_whatsapp_message(text: str, limit: int = WA_MAX_CHARS) -> list[str]:
    """Splits text into chunks <= `limit` characters, preferring newline boundaries."""
    parts: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:
            if current.strip():
                parts.append(current.strip())
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        if len(current) + len(line) + 1 > limit and current:
            parts.append(current.strip())
            current = ""
        current += line + "\n"
    if current.strip():
        parts.append(current.strip())
    return [p for p in parts if p]
