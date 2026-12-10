"""Security helpers: validation, magic-byte checks, escaping, and timing-safe auth."""

from __future__ import annotations

import hmac
import html
import re
import secrets

MAX_TITLE_LEN = 120
MAX_DESC_LEN = 2000
MAX_LOCATION_LEN = 200
MAX_SECRET_LEN = 500
MAX_CONTACT_LEN = 200
MAX_PIN_LEN = 32
MAX_ANSWER_LEN = 500
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_VERIFY_STRIKES = 3

_PIN_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_input(value: str | None, max_len: int) -> str:
    """Strip whitespace, control characters, and enforce maximum length."""
    if not value:
        return ""
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    return cleaned[:max_len]


def escape_html(value: str | None) -> str:
    """Escape HTML special characters for safe output."""
    return html.escape(value or "", quote=True)


def validate_image_magic_bytes(data: bytes) -> str | None:
    """Validate JPEG, PNG, or WEBP magic bytes and size; return MIME type or None."""
    if not data or len(data) > MAX_IMAGE_BYTES or len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def generate_delete_pin(length: int = 6) -> str:
    """Generate a random 6-character alphanumeric delete PIN."""
    return "".join(secrets.choice(_PIN_ALPHABET) for _ in range(length))


def timing_safe_equals(provided: str | None, expected: str | None, case_insensitive: bool = False) -> bool:
    """Compare two secrets using hmac.compare_digest."""
    if not provided or not expected:
        return False
    left = provided.strip()
    right = expected.strip()
    if case_insensitive:
        left = left.lower()
        right = right.lower()
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))
