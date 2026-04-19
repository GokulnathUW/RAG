"""Normalize document text: unicode, whitespace, and simple PDF page edge repetition."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence


def clean_text(text: str) -> str:
    """Normalize unicode and whitespace (collapse excess blank lines and spaces)."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        line = re.sub(r"[ \t]+", " ", line)
        lines.append(line)
    # Collapse runs of empty lines to a single blank line between paragraphs
    out: list[str] = []
    prev_empty = False
    for line in lines:
        empty = line == ""
        if empty:
            if not prev_empty:
                out.append("")
            prev_empty = True
        else:
            out.append(line)
            prev_empty = False
    text = "\n".join(out).strip()
    return text


def _first_non_empty_line(text: str) -> str | None:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return None


def _last_non_empty_line(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if s:
            return s
    return None


def _drop_shared_first_line(pages: list[str], *, min_len: int = 4) -> list[str]:
    if len(pages) < 2:
        return pages
    firsts = [_first_non_empty_line(p) for p in pages]
    if not firsts or any(f is None for f in firsts):
        return pages
    candidate = firsts[0]
    if len(candidate) < min_len:
        return pages
    if not all(f == candidate for f in firsts):
        return pages
    result: list[str] = []
    for p in pages:
        removed = False
        kept: list[str] = []
        for line in p.splitlines():
            if not removed and line.strip():
                if line.strip() == candidate:
                    removed = True
                continue
            kept.append(line)
        result.append("\n".join(kept).strip())
    return result


def _drop_shared_last_line(pages: list[str], *, min_len: int = 4) -> list[str]:
    if len(pages) < 2:
        return pages
    lasts = [_last_non_empty_line(p) for p in pages]
    if not lasts or any(l is None for l in lasts):
        return pages
    candidate = lasts[0]
    if len(candidate) < min_len:
        return pages
    if not all(l == candidate for l in lasts):
        return pages
    result: list[str] = []
    for p in pages:
        lines = p.splitlines()
        removed = False
        kept: list[str] = []
        for line in reversed(lines):
            if not removed and line.strip():
                if line.strip() == candidate:
                    removed = True
                continue
            kept.append(line)
        kept.reverse()
        result.append("\n".join(kept).strip())
    return result


def strip_repeated_page_header_footer(page_texts: Sequence[str]) -> list[str]:
    """If every page shares the same first/last non-empty line, drop those lines once per page."""
    pages = list(page_texts)
    pages = _drop_shared_first_line(pages)
    pages = _drop_shared_last_line(pages)
    return pages
