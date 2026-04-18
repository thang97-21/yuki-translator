"""
Post-processing utilities — deterministic, zero-latency.

Ported from MTLS post_processor/:
  - detect_truncations()   ← TruncationValidator.validate_text()
  - normalize_typography() ← CopyeditPostPass._normalize_file() string transforms only
                             (file I/O and manifest-dependent parts are excluded)
"""

from __future__ import annotations

import re


# ── Typography normalization ──────────────────────────────────────────────────
# Ported from MTLS CopyeditPostPass._QUOTE_MAP + _FULLWIDTH_MAP
# (post_processor/copyedit_post_pass.py:40–78)

_QUOTE_MAP: dict[str, str] = {
    "「": '"',
    "」": '"',
    "『": '"',
    "』": '"',
    "„": '"',
    "‟": '"',
    "‚": "'",
    "‛": "'",
}

_FULLWIDTH_MAP: dict[str, str] = {
    "　": " ",
    "\u00a0": " ",
    "\u2007": " ",
    "\u202f": " ",
    "\ufeff": "",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\u2060": "",
    "！": "!",
    "？": "?",
    "，": ",",
    "．": ".",
    "：": ":",
    "；": ";",
    "（": "(",
    "）": ")",
    "［": "[",
    "］": "]",
}

_ELLIPSIS_VARIANTS = ("……", "．．．", "。。。", "...", ". . .", ". . . .")


def normalize_typography(text: str) -> str:
    """
    Apply deterministic typography cleanup to translated text.

    Ported from MTLS CopyeditPostPass._normalize_file() — string-only transforms.
    File I/O, manifest title map, and _auto_heal_heading are excluded (MTLS-specific).

    Applies in order:
      1. JP quotation bracket replacement
      2. Full-width punctuation and whitespace normalization
      3. Curly-quote conversion (straight pairs → typographic pairs)
      4. Ellipsis normalization (all variants → single …)
      5. Whitespace cleanup (space-before-punctuation, trailing spaces)
      6. Blank-line normalization (3+ consecutive → 2)
    """
    result = text

    # 1. JP quote brackets
    for source, target in _QUOTE_MAP.items():
        result = result.replace(source, target)

    # 2. Full-width characters
    for source, target in _FULLWIDTH_MAP.items():
        result = result.replace(source, target)

    # 3. Curly quotes (ported from _normalize_dialogue_quote_style)
    result = _curl_quotes(result)

    # 4. Ellipsis normalization
    for variant in _ELLIPSIS_VARIANTS:
        result = result.replace(variant, "…")
    result = re.sub(r"(?<!\.)\.{3,}(?!\.)", "…", result)
    result = result.replace("……", "…")
    result = re.sub(r"(?<=\w)[ \t]+…", "…", result)

    # 5. Whitespace cleanup
    result = re.sub(r"[ \t]+([,.;:!?])", r"\1", result)
    result = re.sub(r"[ \t]+$", "", result, flags=re.MULTILINE)

    # 6. Blank line normalization
    result = re.sub(r"\n{3,}", "\n\n", result)
    result = result.lstrip("\n").rstrip() + "\n"

    return result


def _curl_quotes(text: str) -> str:
    """Convert straight double-quote pairs to curly typographic pairs."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    in_fenced = False
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fenced = not in_fenced
            out.append(line)
            continue
        if in_fenced or '"""' in line or "\u201c" in line or "\u201d" in line:
            out.append(line)
            continue
        positions = [
            i for i, ch in enumerate(line)
            if ch == '"' and (i == 0 or line[i - 1] != "\\")
        ]
        pairable = (len(positions) // 2) * 2
        if pairable >= 2:
            chars = list(line)
            for idx in range(pairable):
                chars[positions[idx]] = "\u201c" if idx % 2 == 0 else "\u201d"
            line = "".join(chars)
        out.append(line)
    return "".join(out)


# ── Truncation detection ──────────────────────────────────────────────────────
# Ported from MTLS TruncationValidator.validate_text()
# (post_processor/truncation_validator.py:72)

_TERMINAL = frozenset(".!?\"'…\u3002\uff01\uff1f\u201d\u2019)]*\u2014")
_COLON_LIKE = frozenset(":;,")
_DANGLING = frozenset(
    "and but or that which as when if because while though although".split()
)
_SHORT_ALLOW = frozenset(
    "a an the to of in on at by for it he she we you they i "
    "is up so no do be us me or as if".split()
)


def detect_truncations(text: str) -> list[dict]:
    """
    Detect likely truncated lines in translated text.

    Returns a list of warning dicts:
      [{"line": int, "severity": "CRITICAL"|"HIGH"|"MEDIUM", "text": str}]

    Ported from MTLS TruncationValidator.validate_text()
    (post_processor/truncation_validator.py:72).
    Zero-latency — pure Python, no LLM call.
    """
    lines = text.splitlines()
    warnings: list[dict] = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or len(stripped) < 20:
            continue
        if (
            stripped.startswith("#")
            or stripped.startswith("![")
            or stripped.startswith("```")
            or stripped.startswith("---")
            or stripped in {"◆", "* * *"}
        ):
            continue
        next_line = lines[idx + 1].strip() if idx + 1 < len(lines) else ""
        issue = _check_line(stripped, idx + 1, next_line)
        if issue:
            warnings.append(issue)
    return warnings


def _check_line(stripped: str, line_num: int, next_line: str) -> dict | None:
    last_char = stripped[-1]
    if last_char in _TERMINAL:
        return None

    followed_by_blank = next_line == ""

    if stripped.endswith("-"):
        return {"line": line_num, "severity": "CRITICAL", "text": stripped[-120:]}

    if last_char in _COLON_LIKE:
        if last_char == ":" and not followed_by_blank:
            return None
        sev = "HIGH" if followed_by_blank else "MEDIUM"
        return {"line": line_num, "severity": sev, "text": stripped[-120:]}

    words = re.findall(r"[A-Za-z]+(?:[\'-][A-Za-z]+)?", stripped)
    if not words:
        return None
    last_word = words[-1].lower()

    if last_word in _DANGLING:
        sev = "CRITICAL" if followed_by_blank else "HIGH"
        return {"line": line_num, "severity": sev, "text": stripped[-120:]}

    if followed_by_blank:
        if len(last_word) <= 4 and last_word not in _SHORT_ALLOW:
            return {"line": line_num, "severity": "CRITICAL", "text": stripped[-120:]}
        if len(stripped) >= 40:
            return {"line": line_num, "severity": "HIGH", "text": stripped[-120:]}
        return None

    if len(stripped) >= 40 and len(last_word) <= 4 and last_word not in _SHORT_ALLOW:
        return {"line": line_num, "severity": "CRITICAL", "text": stripped[-120:]}
    if len(stripped) >= 120:
        return {"line": line_num, "severity": "MEDIUM", "text": stripped[-120:]}

    return None
